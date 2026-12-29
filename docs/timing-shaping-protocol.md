# Potential-based reward shaping: isolate delayed credit assignment

The first full-start tabular PPO converges to forced-spend value in the
iid environment, even after 13.1072m transitions per fit. In the same
irreversible equipment MDP, test whether a policy-invariant shaping
potential improves credit assignment without providing optimal actions.
Separate matched full-start PPO versus shaped PPO for both persistence-
observed and context-masked actors. Same 2048 episodes x 16 steps x
400 updates, Adam, GAE, discount, seeds, state/action space and actor class.
No target-domain data, DP supervision or future knowledge.

Potential Phi(t,k) is the discounted remaining contribution from currently
installed assets if regimes were iid with uniform stationary frequencies:
Phi=(mean_r cash(k,r))*sum_{j=1}^{H-t} gamma^j; Phi(H,k)=0.
Use shaped training reward r'=r+gamma*Phi(t+1,k')-Phi(t,k).
It uses only current installed assets and time, same function for all
contexts and masked agents. It is not a learned value of optimal action.
The discounted shaping sum telescopes to -Phi(initial) plus zero terminal,
so exact optimal policies in the original MDP are invariant (Ng, Harada,
Russell 1999, ICML). With empty assets the offset is zero. The agent is
evaluated exclusively on original unshaped economic returns.
Check telescoping and invariant action rankings independently. GPU rollout
uses original reward; apply shaping analytically from recorded state/action
without privileged future information. Checkpoint diagnostics report exact
unshaped return; no stopping/selection based on test results. Compare all
seeds to unshaped full-start and exploring-starts using matched paths and
identical evaluation controls. Report policy gap, wait-vs-invest switch
recovery, and whether the intervention reduces regret; no guarantee.
This isolates delayed reward/credit assignment from economic objective,
exploratory follow-up to observed policy failure.
