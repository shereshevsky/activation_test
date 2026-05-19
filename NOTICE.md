# Third-party code

## nla_inference.py

`nla_inference.py` is vendored unchanged from
[kitft/natural_language_autoencoders](https://github.com/kitft/natural_language_autoencoders)
(commit `047eb8e`, initial public release).

It is the accompanying inference client for the Anthropic Transformer Circuits
post [Natural Language Autoencoders Produce Unsupervised Explanations of LLM
Activations](https://transformer-circuits.pub/2026/nla/index.html), and is
distributed under the Apache-2.0 license. The full upstream LICENSE applies.

If you use NLAs in academic work, please cite the original paper:

```bibtex
@article{frasertaliente2026nla,
  author  = {Fraser-Taliente, Kit and Kantamneni, Subhash and Ong, Euan and
             Mossing, Dan and Lu, Christina and Bogdan, Paul C. and
             Ameisen, Emmanuel and Chen, James and Kishylau, Dzmitry and
             Pearce, Adam and Tarng, Julius and Wu, Alex and Wu, Jeff and
             Zhang, Yang and Ziegler, Daniel M. and Hubinger, Evan and
             Batson, Joshua and Lindsey, Jack and Zimmerman, Samuel and
             Marks, Samuel},
  title   = {Natural Language Autoencoders Produce Unsupervised Explanations
             of LLM Activations},
  journal = {Transformer Circuits Thread},
  year    = {2026},
  url     = {https://transformer-circuits.pub/2026/nla/index.html}
}
```

## Released NLA checkpoints

The Qwen-2.5-7B NLA checkpoints downloaded by the setup instructions
(`kitft/nla-qwen2.5-7b-L20-av` and `kitft/nla-qwen2.5-7b-L20-ar`) are
distributed under Apache-2.0 with the additional inheritance of the
Qwen-2.5-7B base-model license. See the model cards on the Hugging Face Hub.
