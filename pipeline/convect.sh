#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
BASE="$PWD"
PY="${CONVECT_PYTHON:-/usr/bin/python3}"
CFG="$BASE/config.yaml"
STATE="$BASE/estado"
mkdir -p "$STATE"
foreground=0
if [[ ${1:-} == --foreground ]]; then foreground=1; shift; fi
if [[ $# == 0 ]]; then
  printf '%s\n' 'CONVECT — PIPELINE DE ANÁLISE' '1 - Analisar simulação' '2 - Comparar parametrizações' '3 - Sensibilidade' '4 - Análise completa' '5 - Retomar' '6 - Status' '7 - Executar WRF (receita autorizada)' '0 - Sair'
  read -r -p 'Opção: ' opt
  case "$opt" in 1) mode=analisar;; 2) mode=parametrizacoes;; 3) mode=sensibilidade;; 4) mode=completo;; 5) mode=retomar;; 6) mode=status;; 7) mode=executar;; 0) exit 0;; *) exit 2;; esac
  read -r -p 'Caso (C01, C02...): ' caso
  args=("$mode" "$caso")
  if [[ $mode == analisar || $mode == sensibilidade || $mode == executar ]]; then read -r -p 'Experimento ou perturbação: ' exp; args+=("$exp"); fi
  set -- "${args[@]}"
fi
mode=$1; caso=${2:-}; exp=${3:-}
[[ $caso =~ ^C[0-9]{2}$ ]] || { echo 'Caso inválido'; exit 2; }
[[ -z $exp || $exp =~ ^[A-Za-z0-9_-]+$ ]] || { echo 'Experimento inválido'; exit 2; }
rec="$STATE/$caso.args"; log="$STATE/$caso.log"; pid="$STATE/$caso.pid"; lock="$STATE/execucao.lock"
case "$mode" in
status)
  if [[ -f $pid ]] && kill -0 "$(cat "$pid")" 2>/dev/null && ! flock -n "$lock" true; then echo 'EM EXECUÇÃO'; else echo 'SEM EXECUÇÃO ATIVA'; fi
  [[ ! -f $log ]] || tail -n 30 "$log"
  exit 0;;
retomar)
  [[ -s $rec ]] || { echo 'Nenhuma execução registrada para o caso'; exit 2; }
  mapfile -t args < "$rec"; set -- "${args[@]}"; mode=$1; caso=$2; exp=${3:-};;
executar|analisar|parametrizacoes|sensibilidade|completo) ;;
*) echo 'Modo inválido; use analisar, parametrizacoes, sensibilidade, completo, retomar, status'; exit 2;;
esac
if [[ $mode == sensibilidade && -z $exp ]]; then echo 'Informe a perturbação'; exit 2; fi
args=("$mode" "$caso"); [[ -z $exp ]] || args+=("$exp")
# Um único processamento pesado por instalação, sem bloquear consulta de status.
exec 9>"$lock"
flock -n 9 || { echo 'Já existe processamento ativo nesta instalação'; exit 3; }
printf '%s\n' "${args[@]}" > "$rec"
if [[ $foreground == 1 ]]; then
  echo "$$" > "$pid"; "$PY" -u "$BASE/04_sensibilidades_produtos.py" "${args[@]}" --config "$CFG" 2>&1 | tee -a "$log"
else
  # O processo filho herda o descritor bloqueado; nohup preserva execução após desconexão SSH.
  nohup "$PY" -u "$BASE/04_sensibilidades_produtos.py" "${args[@]}" --config "$CFG" </dev/null >>"$log" 2>&1 &
  child=$!; echo "$child" > "$pid"; echo "Iniciado PID $child | log: $log"; echo "Consultar: ./convect.sh status $caso"
fi
