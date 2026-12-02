#!/bin/bash
set -e

# === CONFIGURAZIONE ===
BIN_BGK="../build/bgk-build-acpp/run/bgk2dSYCL"
BIN_MRT="../build/mrt-build-acpp/run/bgk2dSYCL"
INPUT_FILE="bgk.input"
CSV_OUT="results_sweep.csv"

U0="0.1"
ITFIN=20000
ICHECK=500

# Griglie: "lx ly R_cilindro" (R_cilindro=16 costante come nel sorgente C++/SYCL -> D=32)
GRIDS=(
    "200 50 16"
    "400 100 16"
    "800 200 16"
)

# Valori di viscosità da scansionare
VISCS=("0.0200" "0.0100" "0.0050" "0.0035" "0.0025" "0.0015" "0.0010" "0.0005")

# Verifica preliminare degli eseguibili
if [[ ! -x "$BIN_BGK" ]]; then
    echo "ERRORE: Eseguibile BGK non trovato o non eseguibile in: $BIN_BGK"
    exit 1
fi
if [[ ! -x "$BIN_MRT" ]]; then
    echo "ERRORE: Eseguibile MRT non trovato o non eseguibile in: $BIN_MRT"
    exit 1
fi

ABS_BGK=$(realpath "$BIN_BGK")
ABS_MRT=$(realpath "$BIN_MRT")
ABS_CSV=$(realpath "$CSV_OUT")

mkdir -p runs
echo "solver,lx,ly,D,svisc,tau,Re,itfin,iter_reached,diverged,elapsed_sec,mlups" > "$ABS_CSV"

run_case() {
    local solver_name=$1
    local abs_bin=$2
    local lx=$3
    local ly=$4
    local rad=$5
    local svisc=$6
    local diam=$((rad * 2))

    local run_dir="runs/${solver_name}_${lx}x${ly}_visc${svisc}"
    mkdir -p "$run_dir"

    pushd "$run_dir" > /dev/null

    # Crea il file di input isolato dentro la cartella del singolo test
    cat > "$INPUT_FILE" <<EOF
&parameters
lx=$lx
ly=$ly
svisc=$svisc
u0=0.0
u00=$U0
u_inflow=0.0
forcing1=0.0
forcing2=0.0166667
itfin=$ITFIN
ivtim=$((ITFIN + 1000))
isignal=$ICHECK
itsave=$((ITFIN + 1000))
icheck=$ICHECK
irestart=0
init_v=0
ipad=0 /
EOF

    echo ">>> [$solver_name] Grid=${lx}x${ly} (D=$diam) | svisc=$svisc -> $run_dir"

    local t_start=$(date +%s.%N)
    "$abs_bin" > "run.log" 2>&1 || true
    local t_end=$(date +%s.%N)

    local elapsed=$(python3 -c "print(f'{max(float($t_end) - float($t_start), 1e-6):.4f}')")

    # Estrae tau, Re, iter_reached, diverged e MLUPS dal log della run
    read -r tau Re iter_reached diverged mlups <<< $(python3 - "run.log" "$ITFIN" "$lx" "$ly" "$elapsed" "$U0" "$diam" "$svisc" <<'PY'
import sys, re

log_path = sys.argv[1]
itfin = int(sys.argv[2])
lx = int(sys.argv[3])
ly = int(sys.argv[4])
elapsed = float(sys.argv[5])
u0 = float(sys.argv[6])
diam = float(sys.argv[7])
svisc = float(sys.argv[8])

tau = 0.5 + 3.0 * svisc
re_val = (u0 * diam) / svisc
last_iter = 0
diverged = 0
mlups = 0.0

with open(log_path, 'r', errors='ignore') as f:
    for line in f:
        m_tau = re.search(r'tau\s*=\s*([0-9.eE+-]+)', line)
        if m_tau:
            tau = float(m_tau.group(1))
        m_re = re.search(r'Reynolds\s*=\s*([0-9.eE+-]+)', line)
        if m_re:
            parsed_re = float(m_re.group(1))
            if parsed_re > 0.0:
                re_val = parsed_re

        # Controlla arresto esplicito stampato da diagno.cc
        m_div = re.search(r'DIVERGED\s+at\s+iter=\s*(\d+)', line)
        if m_div:
            last_iter = int(m_div.group(1))
            diverged = 1
            break

        # Aggiorna l'ultima iterazione diagnostica valida
        m_diag = re.search(r'DIAG\s+iter=\s*(\d+)', line)
        if m_diag:
            last_iter = int(m_diag.group(1))

        # Leggi "# Mlups <val>" se la run arriva fino in fondo
        m_mlups = re.search(r'#\s*Mlups\s+([0-9.eE+-]+)', line)
        if m_mlups:
            mlups = float(m_mlups.group(1))

if diverged == 0 and last_iter < itfin:
    diverged = 1

# Se il solver si è fermato prima della fine e non ha stampato "# Mlups", calcolalo dal tempo misurato
if mlups <= 0.0 and last_iter > 0 and elapsed > 0.0:
    mlups = (lx * ly * last_iter) / (elapsed * 1e6)

print(f"{tau:.6f} {re_val:.1f} {last_iter} {diverged} {mlups:.2f}")
PY
)

    popd > /dev/null

    echo "$solver_name,$lx,$ly,$diam,$svisc,$tau,$Re,$ITFIN,$iter_reached,$diverged,$elapsed,$mlups" >> "$ABS_CSV"
}

for grid in "${GRIDS[@]}"; do
    read -r lx ly rad <<< "$grid"
    for svisc in "${VISCS[@]}"; do
        run_case "BGK" "$ABS_BGK" "$lx" "$ly" "$rad" "$svisc"
        run_case "MRT" "$ABS_MRT" "$lx" "$ly" "$rad" "$svisc"
    done
done

echo "=== Sweep completato! Dati salvati in $CSV_OUT ==="