#!/bin/bash
# Every ShopPilot step that needs the real local model. Logs: data/processed/sp_<step>.log
# Only some steps:  ONLY="team news" setup/run_shoppilot.sh
cd "$(dirname "$0")/.." || exit 1
export HF_HUB_OFFLINE=1
setup/start-ollama.sh || exit 1
run() { name=$1; shift; [ -n "$ONLY" ] && [[ " $ONLY " != *" $name "* ]] && return; echo "=== $name $(date +%T)"; timeout 3000 setup/py.sh "$@" > "data/processed/sp_$name.log" 2>&1 || echo "FAILED $name"; }
run gateway   -m src.shoppilot.gateway
run tools     -m src.shoppilot.eval_agent tools
run answers   -m src.shoppilot.eval_agent answers
run unseen    -m src.shoppilot.eval_agent unseen
run chat      -m src.shoppilot.eval_agent chat
run attacks   -m src.shoppilot.eval_agent attacks
run judge     -m src.shoppilot.tune_judge
run team      -m src.shoppilot.team
run tickets   -m src.shoppilot.studio tickets
run describe  -m src.shoppilot.studio describe "white hanging heart t-light holder"
run news      -m src.shoppilot.studio news "UK gift retail"
run pdf       -m src.shoppilot.pdf_chat
run graph     -m src.shoppilot.product_graph "Which products do customers from France buy most often?"
run rag_llm   -m src.shoppilot.eval_rag llm
run deep      -m src.shoppilot.deep
echo SHOPPILOT-DONE
