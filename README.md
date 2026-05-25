# Privacy-Aware Data Integration for Enhanced Quantile Inference under Heterogeneity

The experiment code for **Privacy-Aware Data Integration for Enhanced Quantile Inference under Heterogeneity**.

 
## File Structure
```{bash}
submit_code/
├── cli.py              # CLI entrypoint: run subcommands
├── scenarios.py        # Scenario registry and configs
├── runner.py           # Central execution dispatcher
├── biases.py           # Bias generation strategies
├── data.py             # Data and sample generation
├── dp.py               # Differential privacy mechanisms
├── metrics.py          # Evaluation metrics
├── multi_chain.py      # Multi-chain strategies
├── transfer.py         # Transfer/integration methods
├── weights.py          # Weighting and optimization
run.sh                  # Run all scenarios
requirements.txt        # Python dependencies
README.md               # Project documentation (this file)
```


## Quick Start
```bash
# 1. Install dependencies
$ pip install -r requirements.txt

# 2. Run the scenario registry defaults
$ bash run.sh &

```
