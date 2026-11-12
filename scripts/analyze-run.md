---
description: Analyze a judgebias run and save the analysis so it shows in the web app
argument-hint: <run id>
allowed-tools: Bash(.venv/bin/python -m judgebias.cli analyze:*), Bash(python -m judgebias.cli analyze:*), Write
---
Analyze run $ARGUMENTS of this project.

1. Get the brief: run `.venv/bin/python -m judgebias.cli analyze $ARGUMENTS --print`. It holds the
   research questions, the hypotheses, the definition of every number, and the run's bias
   profile and metrics table.
2. Do what the brief asks. Use only numbers from its tables, and reply in the JSON shape it
   specifies.
3. Write that JSON object, and nothing else, to `runs/analysis-$ARGUMENTS.json`.
4. Save it to the run: `.venv/bin/python -m judgebias.cli analyze $ARGUMENTS --save runs/analysis-$ARGUMENTS.json`.
5. Tell me the headline and the verdict on each hypothesis in a few lines. The full analysis is in
   the web app, on the run's "Claude's analysis" tab.
