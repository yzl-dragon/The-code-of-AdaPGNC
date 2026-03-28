## ⚠️ Important Notice

This repository contains code **modified and extended** from the original [AdGD](https://github.com/ymalitsky/adaptive_GD) project by Y. Malitsky and K. Mishchenko.

- **Original Work**: Y. Malitsky and K. Mishchenko, "Adaptive Gradient Descent without Descent" ([arXiv:1910.09529](https://arxiv.org/abs/1910.09529))
- **Original Code**: [https://github.com/ymalitsky/adaptive_GD](https://github.com/ymalitsky/adaptive_GD)
- **Original License**: See [LICENSE](LICENSE) file in this repository.

I have built my own experimental code `AdaPGNC` based on their implementation. Full credit for the foundational adaptive gradient method goes to the original authors.

## About This Project

**AdaPGNC** 

This project uses the core adaptive gradient framework from Malitsky & Mishchenko to implement the BB variant of AdaPGNC. ([arXiv:2510.06079](https://arxiv.org/abs/2510.06079))

## Execution

To generate numerical results, run the following Jupyter notebooks:
- logistic_mush.ipynb -- Run logistic regression on mushroom dataset
- logistic_cov.ipynb -- Run logistic regression on covtype dataset
- logistic_w8a.ipynb -- Run logistic regression on w8a dataset

## Plots

The resulting PDF files are stored in [plots](plots).

## Acknowledgments

Special thanks to Yura Malitsky and Konstantin Mishchenko for developing the adaptive gradient method and sharing their code.

## License & Attribution

**Please cite the original paper if you use this code:**
```bibtex
@article{malitsky2019adaptive,
  title={Adaptive gradient descent without descent},
  author={Malitsky, Yura and Mishchenko, Konstantin},
  journal={arXiv preprint arXiv:1910.09529},
  year={2019}
}