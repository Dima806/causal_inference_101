# Your Model Has No Idea What Causes What

*An accurate model can report the wrong sign. A from-scratch tour of confounders, colliders, and the backdoor criterion: causal inference, no black box.*

You trained a model to predict churn (which customers will leave), and it is good. Then the only question that pays for the model arrives: if we give this customer the discount, will they stay? The model will answer. It should not. Predicting who leaves and deciding what changes who leaves are different jobs, and a model can ace the first while badly misleading you on the second.

To show it with numbers I could not argue with, I built a small world whose truth I wrote down myself: a structural causal model, a few equations that spell out what causes what, with a treatment whose effect I set by hand and a confounder I placed on purpose. A confounder is a common cause that pushes both who gets treated and who recovers. Here the treatment raises recovery for every kind of patient, mild and severe alike. Run the most ordinary analysis anyway and it reports that the treatment hurts, with a small p-value and a tight confidence interval. Every draw is seeded, and the headline results below are asserted in a test suite against that planted truth.

**Prediction is about correlation, decisions are about cause, and the most accurate model in the world cannot tell the two apart.** What follows measures that gap and then closes it.

## An accurate model, answering the wrong question

Start with the medical scenario: a treatment, a severity confounder, and a recovery outcome. Fit an ordinary classifier to predict recovery from severity and treatment, and it does its job: 72 percent accuracy, a ROC AUC of 0.75 (0.5 is a coin flip, 1.0 is perfect). That is a model most teams would ship.

Now ask the question the business actually has. The model predicts who recovers; the decision needs to know what treating someone does to their chance of recovering. The honest causal answer, the thing I planted, is a gain of about 0.17 in recovery probability. The unadjusted comparison of treated and untreated patients gives minus 0.11. It is the same data the accurate model fit, and the naive causal reading comes out backwards.

![Observed association against the planted causal effect](outputs/figures/01_correlation_vs_causation.png)

*The model fits the observed world well. The world you observe and the world where you intervene are not the same place.*

Predictive accuracy measures how well you reproduce the distribution you observed. A causal effect lives in one you never observed, where you reach in and set the treatment yourself. No amount of fit on the first pins down the second.

## The reversal

The way the data is made is the whole trick. For each patient I draw one shared noise value and compute two outcomes: recovery if untreated and recovery if treated. Because the effect is positive and the noise is shared, the treated version is at least as good as the untreated one for everyone.

```python
noise = rng.random(n)                                  # one shared draw per patient
p0 = expit(y_intercept + severity_penalty * severity)  # expit maps a score to a probability in [0, 1]
p1 = expit(y_intercept + effect + severity_penalty * severity)
y0 = (noise < p0).astype(int)                          # recovery if untreated
y1 = (noise < p1).astype(int)                          # recovery if treated; effect > 0 keeps y1 >= y0
```

The treatment helps everyone, and the test suite checks that `y1 >= y0` holds for every row. Then I assign who actually gets treated, and this is where the damage is done. Severe patients are far more likely to be treated, and they recover less often no matter what. So the treated group is packed with people who were going to do badly anyway.

**Split the patients by severity and the treatment helps in both groups. Pool them and it appears to hurt.**

![Recovery rates by severity and overall](outputs/figures/02_simpsons_paradox.png)

*Treated above untreated in both subgroups, treated below untreated once you pool them.*

Among mild patients, treated recovery is 0.79 against 0.61 untreated, a gain of 0.18. Among severe patients, 0.25 against 0.11, a gain of 0.14. Both positive. Overall, treated recovery is 0.40 against 0.51, a loss of 0.11. This is Simpson's paradox, and nothing about the numbers is rigged. It happens whenever a confounder is left unadjusted, which is easy, because the data never flags it for you.

## Where the bias comes from

The culprit has a name, and naming it makes the fix obvious. Severity is a common cause of both treatment and recovery. It opens a path from treatment to recovery that is not the causal one, running from treatment back up to severity and down to recovery (`treatment <- severity -> recovery`, where each arrow means "causes"). A statistical association, a correlation and not a cause, flows along that path, and the naive estimate mistakes it for an effect.

![The confounder and the backdoor path](outputs/figures/03_backdoor_path.png)

*The red arrows are the non-causal path. Adjusting for severity blocks it.*

The rule for what to control for is the backdoor criterion: adjust for a set of variables that blocks every backdoor path, meaning every path that reaches the treatment through an arrow pointing into it, while containing nothing the treatment itself causes. Here that set is a single variable, severity. Adjust for it and the leak is sealed. **The causal graph decides what to adjust for. Your fit cannot.** You cannot read it off the data alone. Turn up only the confounding, the degree to which severe patients are steered toward treatment, and the naive estimate slides from the truth, through zero, to the wrong sign. The adjusted estimate holds steady throughout.

## The fix, three ways

Three standard repairs recover the planted effect, each a few lines of code.

Stratification estimates the effect inside each severity group, where treatment is no longer tangled with severity, then recombines the group estimates weighted by group size.

```python
ate = 0.0
for s in (0, 1):                                 # split on the confounder
    g = df[df.severity == s]
    within = g[g.treatment == 1].recovery.mean() - g[g.treatment == 0].recovery.mean()
    ate += (len(g) / len(df)) * within           # recombine, weighted by stratum size
```

Inverse-probability weighting estimates each patient's propensity score, the chance of being treated given severity, then weights each patient by the inverse of the probability of the arm they actually landed in. In the reweighted population treatment no longer depends on severity, so a plain weighted difference is unbiased, provided the treatment model is right and every patient could have gone either way.

The g-formula fits an outcome model, predicts each patient's recovery as treated and as untreated, and averages the difference.

All three land in the same place, and that place is the truth. The naive difference in means gives minus 0.111, a 95 percent interval of -0.142 to -0.080, sign flipped. The three fixes agree: stratification plus 0.163, weighting plus 0.163, the g-formula plus 0.162, every interval covering the planted truth of plus 0.172.

![Every backdoor fix recovers the planted effect](outputs/figures/04_estimates_vs_truth.png)

*Blue intervals cover the truth, the red one does not.*

The naive estimate misses by 0.28 and lands on the wrong side of zero. The three adjusted estimates are within a hundredth or two of the planted value. One caveat carries all three: they only work where treated and untreated patients overlap. If some kind of patient is always or never treated, there is no comparison to make for them, and no method invents one. Check that overlap before you trust the number.

## The control that hurts

The lesson so far sounds like "adjust for more variables," and that is exactly the wrong lesson. Build a scenario where the treatment is randomized and has no effect at all, and where the treatment and the outcome both influence a third variable. That third variable is a collider.

![Adjusting for a collider invents an effect](outputs/figures/05_collider_bias.png)

*With no adjustment the randomized estimate is zero, which is correct. Adjust for the collider and an effect appears from nothing.*

With no adjustment the estimate is zero, the truth, because the treatment was randomized. Adjust for the collider and a false effect of about minus 0.17 appears out of two unrelated causes. Adjusting for a common effect of treatment and outcome creates an association that was never there, and the backdoor criterion catches it in advance: the collider is something the treatment causes, so it is disqualified. **Controlling for everything manufactures the very bias you set out to remove.**

## What randomization buys

Go back to the medical data and change one thing: assign the treatment at random instead of by severity. Nothing else moves, same outcome equation, same patients.

![A randomized estimate against a confounded one](outputs/figures/06_randomized_vs_observational.png)

*Randomization makes the naive estimate correct with no adjustment at all.*

The naive estimate on the randomized data is 0.175, right on the truth, with no adjustment, no graph, no modeling of severity. That is what randomization buys: it breaks the link between treatment and every confounder at once, the ones you measured and the ones you did not. An observational estimate, one from data you only watched with no experiment, can match it, as the three fixes did, but only on an assumption the data cannot check: that you have accounted for every confounder. **An observational causal estimate is valid if the graph is right, and it is never a proof that it is.** State that assumption out loud every time.

## A real one, from 1973

None of this is an artifact of my simulator. Berkeley's graduate admissions in 1973 looked biased against women overall, yet in most departments the gap ran the other way. Women applied more often to the competitive departments with low admission rates, so the pooled figure pointed one way and the department figures the other. Department is the confounder.

![Berkeley 1973 admission rates by department and overall](outputs/figures/06_berkeley_paradox.png)

*Higher for women in most departments, lower overall. Data: Bickel, Hammel and O'Connell (1975); chart by author.*

Overall, 45 percent of men were admitted against 30 percent of women, yet women were admitted at higher rates in four of the six departments and only slightly lower in the other two. Same shape as the medical data, same resolution: adjust for the confounder and the paradox dissolves.

## What to take away

Decide whether your question is predictive or causal before you reach for a model, because the model cannot tell you and will answer either way. If the question is causal, the graph decides what to adjust for, not the fit and not your instinct to throw in every column. Adjust for confounders, and leave colliders and mediators alone. A mediator sits on the path from treatment to outcome, so adjusting for it hides part of the effect you want to keep. When you cannot be sure the graph is complete, say so rather than dressing an assumption up as a result.

Randomize when you can, because it settles all of this for free. When you cannot, the tools here recover the truth, as long as you have the right graph and the overlap to support it. And the next time a dashboard hands you a clean coefficient and calls it the effect of something, remember this data: 0.75 AUC on the prediction, and a naive causal number that came out backwards, confidently, with a tight interval around it.

The library, the six notebooks that build this in order, and every figure above are in the repository below, where the sign flip, the recovery after adjustment, and the collider bias are each asserted against the planted truth.

https://github.com/Dima806/causal_inference_101

---

Suggested Medium tags, in order: Causal Inference, Data Science, Statistics, Machine Learning, Python
