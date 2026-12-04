# Derivation checks

A script here checks a formula that was derived by hand against PyTorch autograd. It produces
no fixture and is not run by `gt`: it prints the largest difference for every case and fails
on an assertion when a formula is wrong.

A derivation check is a step before a test suite. It shows that the formula on paper is right;
it does not show that an implementation follows the formula. Fixtures for gradients are not
produced yet (see "What's not covered by this contract yet" in [`CONTRACT.md`](../../CONTRACT.md)).

- `sdpa_backward_check.py`: the backward pass of scaled dot-product attention, for every option
  of the forward (scale, causal, key-padding lengths, sliding window, dense mask, grouped-query
  attention, decode step with cached keys). The derivation is in SKaiNET core's documentation,
  page "Attention backward".

How to run, from the `pytorch` directory with your environment activated:

```bash
python derivations/sdpa_backward_check.py
```
