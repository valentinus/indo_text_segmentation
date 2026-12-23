@echo off
REM Always run from the repository root, wherever the script is started from
cd /d "%~dp0..\.."
REM Open-weight LLM segmentation: Sahabat-AI (Gemma 2 9B, 4-bit), number of sections NOT given (k-free; the model decides), zero-shot,
REM on a fixed sample of 100 documents per language. Run from the repository root.
REM Every answer is cached in results_gpu\<lang>\llm_cache\, so an interrupted run resumes where it stopped.
set PYTHONWARNINGS=ignore
set TORCHDYNAMO_DISABLE=1
for %%L in (jv su min mad ban id) do (
  echo === %%L
  python main.py --lang %%L --method llm --llm-backend hf ^
    --llm-model GoToCompany/gemma2-9b-cpt-sahabatai-v1-instruct --llm-4bit --llm-mode free --llm-shots 0 ^
    --strip-heading-echo --max-docs 100 --workers 1 --tag sahabat_free0 --results-dir results_gpu
)
echo DONE. Zip the results_gpu folder and send it back.
pause
