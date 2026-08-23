# Define veto forecasting and evaluation

Type: grilling
Status: resolved
Blocked by: 01, 06

## Question

How should the system forecast a complete ban/pick sequence when rules are known, fall back when they are not, combine both teams' recency, preference, strength, weakness, format, pool, and side choice, expose probabilities and reasons, and measure calibration against actual vetoes?

## Answer

Use a rule-constrained sequential simulator over the applicable format and Official Map pool. At each ban, pick, or side-choice step, score legal actions from both teams' recent preference, avoidance, strength, weakness, opponent interaction, and opportunity counts inside the Meta Window, then propagate uncertainty through the remaining sequence.

Return ranked complete sequences and per-step probabilities with the decisive numeric inputs and missing-data warnings. When exact rules are unavailable, use a clearly labeled generic format prior and lower confidence. Evaluate held-out forecasts against actual vetoes using per-step accuracy, full-sequence accuracy, log loss or Brier score, and calibration by probability bucket.
