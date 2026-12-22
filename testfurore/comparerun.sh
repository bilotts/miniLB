#!/usr/bin/env bash
set -euo pipefail

# Uso: bash comparerun.sh [single|double|all]
PREC_ARG="${1:-all}"

INPUT_FILE="bgk.input"
U0="0.1"
ITFIN=20000
ICHECK=500

# Griglie: "lx ly R_cilindro" (D = 2 * R_cilindro = 32 costante)
GRIDS=(
    "200 50 16"
    "400 100 16"
    "800 200 16"
)

# Valori di viscosita' da scansionare
VISCS=("0.0200" "0.0100" "0.0050" "0.0035" "0.0025" "0.0015" "0.0010" "0.0005")

write_input() {
    local lx=$1
    local ly=$2
    local svisc=$3
    local iters=$4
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
itfin=$iters
ivtim=$((iters + 1000))
isignal=$ICHECK
itsave=$((iters + 1000))
icheck=$ICHECK
irestart=0
init_v=0
ipad=0 /
EOF
}

warmup_solver() {
    local name=$1
    local bin=$2
    local prec_tag=$3
    local wdir="runs/_warmup_${prec_tag}_${name}"
    mkdir -p "$wdir"
    pushd "$wdir" > /dev/null
    write_input 200 50 "0.0200" 200
    "$bin" > /dev/null 2>&1 || true
    popd > /dev/null
    rm -rf "$wdir"
}

run_case() {
    local solver_name=$1
    local abs_bin=$2
    local prec_tag=$3
    local lx=$4
    local ly=$5
    local rad=$6
    local svisc=$7
    local abs_csv=$8
    local diam=$((rad * 2))

    local run_dir="runs/${prec_tag}/${solver_name}_${lx}x${ly}_visc${svisc}"
    mkdir -p "$run_dir"

    pushd "$run_dir" > /dev/null
    write_input "$lx" "$ly" "$svisc" "$ITFIN"

    echo ">>> [${prec_tag} | $solver_name] Grid=${lx}x${ly} (D=$diam) | svisc=$svisc"

    local t_start=$(date +%s.%N)
    "$abs_bin" > "run.log" 2>&1 || true
    local t_end=$(date +%s.%N)

    local wall_sec=$(python3 -c "print(f'{max(float($t_end) - float($t_start), 1e-6):.4f}')")

    read -r tau Re iter_reached diverged mlups_solver mlups_wall mlups_valid <<< $(python3 - "run.log" "$ITFIN" "$lx" "$ly" "$wall_sec" "$U0" "$diam" "$svisc" <<'PY'
import sys, re

log_path = sys.argv[1]
itfin = int(sys.argv[2])
lx = int(sys.argv[3])
ly = int(sys.argv[4])
wall_sec = float(sys.argv[5])
u0 = float(sys.argv[6])
diam = float(sys.argv[7])
svisc = float(sys.argv[8])

tau = 0.5 + 3.0 * svisc
re_val = (u0 * diam) / svisc
last_iter = 0
diverged = 0
mlups_solver = 0.0
loop_sec = 0.0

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

        m_div = re.search(r'DIVERGED\s+at\s+iter=\s*(\d+)', line)
        if m_div:
            last_iter = int(m_div.group(1))
            diverged = 1
            break

        m_diag = re.search(r'DIAG\s+iter=\s*(\d+)', line)
        if m_diag:
            last_iter = int(m_diag.group(1))

        m_time = re.search(r'#\s*Time\s+([0-9.eE+-]+)', line)
        if m_time:
            loop_sec = float(m_time.group(1))

        m_mlups = re.search(r'#\s*Mlups\s+([0-9.eE+-]+)', line)
        if m_mlups:
            mlups_solver = float(m_mlups.group(1))

if diverged == 0 and last_iter < itfin:
    diverged = 1

if mlups_solver <= 0.0 and loop_sec > 0.0 and last_iter > 0:
    mlups_solver = (lx * ly * last_iter) / (loop_sec * 1e6)

mlups_wall = (lx * ly * last_iter) / (wall_sec * 1e6) if last_iter > 0 else 0.0

if diverged == 0 and mlups_solver > 0.0:
    mlups_valid = f"{mlups_solver:.2f}"
else:
    mlups_valid = "NaN"

print(f"{tau:.6f} {re_val:.1f} {last_iter} {diverged} {mlups_solver:.2f} {mlups_wall:.2f} {mlups_valid}")
PY
)

    popd > /dev/null

    echo "$solver_name,$lx,$ly,$diam,$svisc,$tau,$Re,$ITFIN,$iter_reached,$diverged,$wall_sec,$mlups_solver,$mlups_wall,$mlups_valid" >> "$abs_csv"
}

run_sweep_for_prec() {
    local prec_tag=$1
    local bin_bgk="../build/bgk-${prec_tag}-build-dpcpp/run/bgk2dSYCL"
    local bin_mrt="../build/mrt-${prec_tag}-build-dpcpp/run/bgk2dSYCL"
    local bin_gemm="../build/mrtgemm-${prec_tag}-build-dpcpp/run/bgk2dSYCL"
    local csv_out="results_sweep_${prec_tag}.csv"

    for bin_path in "$bin_bgk" "$bin_mrt" "$bin_gemm"; do
        if [[ ! -x "$bin_path" ]]; then
            echo "ERRORE: Eseguibile non trovato o non eseguibile in: $bin_path"
            exit 1
        fi
    done

    local abs_bgk=$(realpath "$bin_bgk")
    local abs_mrt=$(realpath "$bin_mrt")
    local abs_gemm=$(realpath "$bin_gemm")
    local abs_csv=$(realpath "$csv_out")

    mkdir -p "runs/${prec_tag}"
    echo "solver,lx,ly,D,svisc,tau,Re,itfin,iter_reached,diverged,wall_sec,mlups_solver,mlups_wall,mlups_valid" > "$abs_csv"

    echo "=== Warm-up runtime SYCL/DPC++ (${prec_tag}) ==="
    warmup_solver "BGK" "$abs_bgk" "$prec_tag"
    warmup_solver "MRT" "$abs_mrt" "$prec_tag"
    warmup_solver "MRT_GEMM" "$abs_gemm" "$prec_tag"

    for grid in "${GRIDS[@]}"; do
        read -r lx ly rad <<< "$grid"
        for svisc in "${VISCS[@]}"; do
            run_case "BGK" "$abs_bgk" "$prec_tag" "$lx" "$ly" "$rad" "$svisc" "$abs_csv"
            run_case "MRT" "$abs_mrt" "$prec_tag" "$lx" "$ly" "$rad" "$svisc" "$abs_csv"
            run_case "MRT_GEMM" "$abs_gemm" "$prec_tag" "$lx" "$ly" "$rad" "$svisc" "$abs_csv"
        done
    done

    echo "=== Sweep ${prec_tag} completato! Dati salvati in $csv_out ==="
}

case "${PREC_ARG,,}" in
    single)
        run_sweep_for_prec "single"
        ;;
    double)
        run_sweep_for_prec "double"
        ;;
    all)
        run_sweep_for_prec "single"
        run_sweep_for_prec "double"
        ;;
    *)
        echo "Precisione non valida: ${PREC_ARG}. Usa single, double o all."
        echo "Uso: $0 [single|double|all]"
        exit 1
        ;;
esac
