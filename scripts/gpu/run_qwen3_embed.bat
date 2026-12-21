@echo off
REM Always run from the repository root, wherever the script is started from
cd /d "%~dp0..\.."
REM Qwen3-Embedding-0.6B segmentation on the full corpora (Indonesian: the same 2000-document sample as
REM the other encoders). Run from the repository root. Results: results_gpu\<lang>\bert\qwen3emb.pkl
REM Re-running skips the languages that are already done.
set PYTHONWARNINGS=ignore
for %%L in (jv su min mad ban id) do (
  if exist results_gpu\%%L\bert\qwen3emb.pkl (
    echo === %%L already done
  ) else (
    echo === %%L
    if "%%L"=="id" (
      python main.py --lang %%L --method bert --strip-heading-echo --bert-model Qwen/Qwen3-Embedding-0.6B ^
        --bert-pooling last --device cuda --workers 1 --max-docs 2000 --tag qwen3emb --results-dir results_gpu
    ) else (
      python main.py --lang %%L --method bert --strip-heading-echo --bert-model Qwen/Qwen3-Embedding-0.6B ^
        --bert-pooling last --device cuda --workers 1 --tag qwen3emb --results-dir results_gpu
    )
  )
)
echo DONE. Zip the results_gpu folder and send it back.
pause
