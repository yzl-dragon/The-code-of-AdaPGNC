## ⚠️ Important Notice

This repository contains code **modified and extended** from the original [NPG](https://github.com/hoaiphamthi/NPG-for-composite-models) project by Pham Thi Hoai and Nguyen Pham Duy Thai.

- **Original Work**: Pham Thi Hoai and Nguyen Pham Duy Thai, "Composite optimization models via proximal gradient method with a novel enhanced adaptive stepsizes" (https://optimization-online.org/2024/06/composite-optimization-models-via-proximal-gradient-method-with-increasing-adaptive-stepsizes/)
- **Original Code**: [https://github.com/hoaiphamthi/NPG-for-composite-models](https://github.com/hoaiphamthi/NPG-for-composite-models)
- **Original License**: See [LICENSE](LICENSE) file in this repository.

I have built my own experimental code `AdaPGNC` based on their implementation. Full credit for the foundational adaptive gradient method goes to the original authors.

## About This Project

**AdaPGNC** 

This project uses the core framework from Pham Thi Hoai and Nguyen Pham Duy Thai to implement AdaPGNC. ([arXiv:2510.06079](https://arxiv.org/abs/2510.06079))

## Execution
- The file `run_experiment.py` is designed to run multiple sizes and random datasets in a single execution.
- The file `NMF.py` is designed to run a excution with a single size and a random dataset.

### Results
- The `Results_NPG.xlsx` contains the results of all the experiments.

## Acknowledgments

Special thanks to Pham Thi Hoai and Nguyen Pham Duy Thai for developing the NPG method and sharing their code.

## License & Attribution

**Please cite the original paper if you use this code:**
```bibtex
@article{hoaia2010composite,
  title={Composite optimization models via proximal gradient method with a novel enhanced adaptive stepsize},
  author={Hoaia, Pham Thi and Thaia, Nguyen Pham Duy},
  journal={Optimization Online, preprint, https://optimization-online. org/2010/08/2714},
  year={2010}
}