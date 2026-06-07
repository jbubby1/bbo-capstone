# References

The references that have shaped this project's methodology, organized by how directly they were engaged with.

## Engaged with in the project's reasoning

These are the sources whose specific claims or approaches the project draws on directly.

- **Calandra, R., et al. (2014). "Bayesian Gait Optimization for Bipedal Locomotion."** *Learning and Intelligent Optimization*. The closest published methodological parallel: a GP with UCB and per-dimension length-scales applied to an 8-parameter robot-control problem where each evaluation is expensive. The paper's observation that BO is "currently limited to optimizing 10–20 parameters" matches what this project has seen on its 6D and 8D functions, where GP reliability degrades as dimensionality grows.

- **Strang, G. (2018). "The Functions of Deep Learning."** *Notices of the American Mathematical Society*. Used as the framing reference for the small-MLP cross-check in this project. Strang treats generalization as the essential requirement, which is what the cross-validation R^2 feasibility check is verifying. The project's NN feasibility failures across most functions are a concrete instance of the difficulty Strang highlights when the training set is small.

- **KeltaZ (2024). "Mastering Bayesian Optimization in Data Science."** Practitioner article. Two takeaways the project draws on: (1) there is no single best acquisition function, which motivates running UCB / PI / EI together rather than picking one; (2) dimensionality and "nasty objective functions" are two of BO's known practical challenges, both of which this project has encountered in F1 (essentially flat) and the 6D / 8D functions.

## Looking ahead — read next

References cited by Calandra and across the BO literature that this project has not yet worked through but would read first to deepen its theoretical grounding.

- **Brochu, E., Cora, V. M., and de Freitas, N. (2010). "A Tutorial on Bayesian Optimization of Expensive Cost Functions, with Application to Active User Modeling and Hierarchical Reinforcement Learning."** The accessible introduction to GPs and acquisition functions; recommended starting point for someone who knows BO at the practitioner level and wants to understand the choices the textbook acquisition functions are making.

- **Snoek, J., Larochelle, H., and Adams, R. P. (2012). "Practical Bayesian Optimization of Machine Learning Algorithms."** The paper that established BO as a hyperparameter-tuning standard; covers the practical considerations (kernel choice, acquisition function choice, parallel evaluations) that distinguish a working BO system from a textbook one.

- **Jones, D. R., Schonlau, M., and Welch, W. J. (1998). "Efficient Global Optimization of Expensive Black-Box Functions."** The original Efficient Global Optimization paper. Where Expected Improvement (EI) comes from.

- **Rasmussen, C. E., and Williams, C. K. I. (2006). *Gaussian Processes for Machine Learning*.** The textbook reference for Gaussian Processes. Theory grounding for the kernel choices, hyperparameter optimization, and length-scale interpretation that this project uses.

- **Apple Machine Learning Research (2023). "Rapid and Scalable Bayesian A/B Testing."** Different application area (A/B testing rather than function optimization), but a worked example of Bayesian methods scaled to many simultaneous experiments. Useful for thinking about what Bayesian inference looks like outside the small-`n` setting this project operates in.

## Software references

The libraries this project actually uses, and the libraries on the "would try next" list.

**In use:**
- **scikit-learn** for the GP, SVM, RF, GB, and the cross-validation utilities. Single library covering all five model types is the main reason it was the default choice.
- **NumPy** for array work and the candidate sampling.
- **SciPy** for `norm.cdf` / `norm.pdf` in the acquisition functions.
- **TensorFlow / Keras** for the small MLP and `GradientTape` for input-gradient extraction.
- **Matplotlib** for the per-function progression plots.

**Looking ahead — would try next:**
- **PyTorch** as an alternative deep-learning framework. The weekly cycle of this project is closer to prototyping than to production, which fits PyTorch's typical use case better than TensorFlow's. Switching frameworks mid-project did not have a strong enough justification, but a from-scratch rebuild would likely use PyTorch.
- **BoTorch** (Bayesian Optimization in PyTorch) and **Optuna** (general-purpose hyperparameter optimization). Both are BBO-specific libraries that come up across the practitioner discussions; using one would let the project compare a hand-built GP+acquisition stack against a maintained library implementation.
