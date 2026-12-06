# Signal selection for portfolio hedging

Use Python, NumPy and Matplotlib. The historical inputs are archived alongside the experiments.

From final_information_paper run, in order:

    python multidate.py
    python certify.py
    python figure.py

From synthesis_nov10 run:

    python feedback.py
    python verify.py
    python releases.py

The dynamic arrays contain three methods in learned, random, fixed order and one value per independent path. Each value maximizes over investment dates and states. The 12-date certificate experiment checks the direct scorer against a second algebraic implementation on the same histories. The two-date delayed-label experiments retain all main-panel paired path scores. The historical script validates prefix invariance and reconstructs the complete-quarter replay, including a block bootstrap. The raw workbook and public release calendar are included for faithful reproduction. No training or evaluation service is required.
