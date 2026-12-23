@echo off
REM Quick check (a few minutes): Sahabat-AI segmentation on 3 Javanese documents, printing any error.
REM Close every other program that uses the GPU first (e.g. the Sahabat-AI summarizer).
cd /d "%~dp0..\.."
set TORCHDYNAMO_DISABLE=1
nvidia-smi
python main.py --lang jv --method llm --llm-backend hf ^
  --llm-model GoToCompany/gemma2-9b-cpt-sahabatai-v1-instruct --llm-4bit --llm-mode k --llm-shots 0 ^
  --strip-heading-echo --max-docs 3 --workers 1 --tag sahabat_test --results-dir results_gpu_test
echo.
echo If you see "LLM call FAILED", copy that message. Otherwise the answers are in:
type results_gpu_test\jv\llm_cache\*.jsonl
pause
