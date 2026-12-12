# Causal time series examples

Start with [Simpson’s paradox](simpsons_paradox.py). It simulates demand, price,
and sales, so you can compare the predicted effect of a price change with the
known effect. The [model guide](../../src/gluonts/torch/model/causal_dag/README.md)
explains the graph, training objective, and counterfactual assumptions.

## Run the examples

From the repository root, use a Python environment with the GluonTS Torch
dependencies and Matplotlib installed. Run the scripts directly so they can
import [the shared evaluation helper](evaluation.py). Omit the plot flags to
print results without writing images.

```sh
export PYTHONPATH=src
python examples/causal_dag/simpsons_paradox.py \
    --output-plot examples/causal_dag/plots/simpsons_paradox.png \
    --counterfactual-plot examples/causal_dag/plots/pearl_counterfactual.png
python examples/causal_dag/dominicks_oj.py --output-plot examples/causal_dag/plots/dominicks_oj.png
python examples/causal_dag/ercot.py --output-plot examples/causal_dag/plots/ercot_houston.png
python examples/causal_dag/m5.py --output-plot examples/causal_dag/plots/m5_walmart.png
python examples/causal_dag/ett.py --output-plot examples/causal_dag/plots/ett.png
```

## Data

| Script | Question | Data source |
| --- | --- | --- |
| [Synthetic retail](simpsons_paradox.py) | How does confounding change the estimated price effect? | Generated locally |
| [Dominick’s orange juice](dominicks_oj.py) | How do price and advertising interact? | Downloads the retail panel or accepts `--csv-path` |
| [ERCOT Houston](ercot.py) | How might reducing load change a price spike? | Downloads hourly observations or accepts `--csv-path` |
| [Walmart M5](m5.py) | How do sales respond to SNAP and store traffic? | Reads `calendar.csv`, `sell_prices.csv`, and `sales_train_validation.csv` from `~/.gluonts/m5` or `--m5-dir` |
| [ETT](ett.py) | How might load shedding affect transformer oil temperature? | Loads `ett_small_1h` from the GluonTS dataset repository |

## Interpret the results

GluonTS scores the observational forecasts overall and by node. Compare MAE
within a node because the units differ. The paired intervention estimates
share random quantiles. Their Monte Carlo standard errors describe simulation
noise for a fitted model. Real-world effects depend on the assumed graph
and cannot be validated by observational forecast accuracy alone.

## Read the plots

Start with the [price effect](plots/simpsons_paradox.png). Compare the pooled
trend with the trends within demand groups, then check the estimated effect
against the known effect at each horizon. The [counterfactual comparison](plots/pearl_counterfactual.png)
shows how much the answer changes when the model can use the observed event
to infer latent shocks under the fitted model.

In [ERCOT](plots/ercot_houston.png), [M5](plots/m5_walmart.png), and
[ETT](plots/ett.png), both curves use the same intervention.
“From history” samples new shocks given the history and the specified action.
“With event data” also uses the observed outcomes to infer shocks and reuses
those shocks when simulating the alternative.

ERCOT sets daily peak load to 80% of the observed load in the selected window.
ETT halves all six observed load channels for the selected day. These are
retrospective scenarios because their action paths use future measurements.
M5 instead sets SNAP to zero throughout the horizon. The highlighted days
show when SNAP was actually available.

Forecast bands span the 5th to 95th percentiles. In panels that average
windows or items, each simulated draw is averaged before taking percentiles.
The band then describes variation in that average.

[Dominick’s](plots/dominicks_oj.png) compares pricing and advertising policies
against a common baseline of regular price without advertising.
