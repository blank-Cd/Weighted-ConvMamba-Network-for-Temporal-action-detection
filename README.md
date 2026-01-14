# Weighted ConvMamba Network for Temporal Action Detection

This repository provides the implementation of **Weighted ConvMamba Network (WCMN)** for temporal action detection.

Currently, we release the **core components** of the proposed method, including:

- **ACB (Adaptive Convolution Block)**  
- **WSB (Weighted State-space Block)**

These modules are the key building blocks of WCMN and are designed to enhance local temporal modeling and weighted state updates for temporal action detection.

The complete codebase is still under active整理 and refactoring.  
We will gradually clean up the code structure, add training and evaluation scripts, and provide detailed usage instructions in future updates.

---

## Released Components

- `ACB`: A multi-branch convolutional module for adaptive local temporal context modeling.  
- `WSB`: A weighted state-space module that balances historical and current token information during temporal modeling.

These components can be easily integrated into existing temporal backbones (e.g., Mamba-based or convolutional architectures).

---

## TODO

- [ ] Clean and refactor the full training pipeline  
- [ ] Release configuration files for THUMOS14 / ActivityNet  
- [ ] Add training and evaluation scripts  
- [ ] Provide detailed documentation and usage examples  
- [ ] Release pretrained models  

---

## Notes

This repository is intended for **research purposes**.  
If you find the code useful, please consider citing our paper.

More updates will be released soon.
