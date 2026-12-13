export function policy(scores, temperature) {
  if (!Number.isFinite(temperature) || temperature < 0.02 || temperature > 2)
    throw new Error("Temperature must be from 0.02 to 2.");
  return scores.map((row) => {
    const scaled = row.map((v) => v / temperature);
    const largest = Math.max(...scaled);
    const exp = scaled.map((v) => Math.exp(v - largest));
    const total = exp.reduce((a, b) => a + b, 0);
    return exp.map((v) => v / total);
  });
}
export function calculate(item, temperature) {
  return item.arms.map((arm) => {
    const probabilities = policy(arm.scores, temperature);
    const value =
      probabilities.reduce(
        (total, row, s) =>
          total + row.reduce((sum, p, a) => sum + p * item.rewards[s][a], 0),
        0,
      ) / 2;
    return { arm: arm.arm, probabilities, value };
  });
}
export function partialTarget(item, state, action, arm, rounds) {
  const cells = item.contributions[state][action];
  const totalWeight = cells.reduce((s, c) => s + c.weights[arm], 0);
  return totalWeight
    ? cells.slice(0, rounds).reduce((s, c) => s + c.weighted_sums[arm], 0) /
        totalWeight
    : 0;
}
