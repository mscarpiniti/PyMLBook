# Python for Machine Learning

This repository contains all the sorce code of [**Python for Machine Learning**](https://www.amazon.it/dp/B0HKNG117D) book, in the form of Jupyter notebooks.
The book, based on the author's teaching experience, aims to introduce the fundamental concepts of Python with applications in machine learning and its applications.

<img title="Python for Machine Learning" alt="Python for Machine Learning" src="PyML.jpg" width="200">


## Index
1. [Introduction](Notebooks/1_Introduction.ipynb)
2. [Python environment](Notebooks/2_Python_environment.ipynb)
3. [Python basics](Notebooks/3_Python_basics.ipynb)
4. [Python coding](Notebooks/4_Python_coding.ipynb)
5. [Main Python libraries](Notebooks/5_Main_Python_libraries.ipynb)
6. [Data manipulation](Notebooks/6_Data_manipulation.ipynb)
7. [Exploratory Data Analysis](Notebooks/7_Exploratory_Data_Analysis.ipynb)
8. [Introduction to machine learning](Notebooks/8_Introduction_to_machine_learning.ipynb)
9. [Optimization for machine learning](Notebooks/9_Optimization_for_machine_learning.ipynb)
10. [Adaptive filtering](Notebooks/10_Adaptive_filtering.ipynb)
11. [Machine learning from scratch](Notebooks/11_Machine_learning_from_scratch.ipynb)
12. [The Scikit-learn library](Notebooks/12_The_Scikit-learn_library.ipynb)
13. [Data preparation](Notebooks/13_Data_preparation.ipynb)
14. [Model evaluation](Notebooks/14_Model_evaluation.ipynb)
15. [Ensemble learning](Notebooks/15_Ensemble_learning.ipynb)
16. [Underfitting and overfitting](Notebooks/16_Underfitting_and_overfitting.ipynb)
17. [Probability density estimation](Notebooks/17_Probability_density_estimation.ipynb)
18. [Clustering](Notebooks/18_Clustering.ipynb)
19. [Complete machine learning projects](Notebooks/19_Complete_machine_learning_projects.ipynb)
20. [Reinforcement learning](Notebooks/20_Reinforcement_learning.ipynb)
21. [Concluding remarks](Notebooks/21_Concluding_remarks.ipynb)
<ol type="A">
<li><a href="Notebooks/A_Data_representation_and_sampling.ipynb">Data representation and sampling</a></li>
<li><a href="Notebooks/B_Probability_and_stochastic_processes.ipynb">Probability and stochastic processes</a></li>
<li><a href="Notebooks/C_Estimation_theory.ipynb">Estimation theory</a></li>
<li><a href="Notebooks/D_Metaheuristic_optimization.ipynb">Metaheuristic optimization</a></li>
<li><a href="Notebooks/E_Reproducible_machine_learning.ipynb">Reproducible machine learning</a></li>
<li><a href="Notebooks/F_Ethics_and_responsible_machine_learning.ipynb">Ethics and responsible machine learning</a></li>
</ol>


## About
The book, based on the author's teaching experience, aims to introduce basic Python programming and the fundamental concepts of machine learning through a practical and progressive approach. It is designed as an active learning resource. Readers are encouraged to reproduce the examples and investigate the effects of different hyperparameters.


## Python requirements
The book was written and tested with Python 3.12, though other Python 3.x versions should work in nearly all cases.


If you have Git installed, you can clone the book repository, otherwise simply download it and move to the correct folder:
```
git clone https://github.com/mscarpiniti/PyMLBook.git
cd PyMLBook
```


To use the code, it is suggested to create a new Python 3.12 environment (i.e., `PyML`) with Spyder and `pip`:
```
conda create -n PyML python=3.12 Spyder pip
```

Then activate the environment and install all requirements:
```
conda activate PyML
pip install -r requirements.txt
```

#### Want to play with these notebooks online without having to install anything?

Open this repository in [Colaboratory](https://colab.research.google.com/github/mscarpiniti/PyMLBook/blob/master/):
<a href="https://colab.research.google.com/github/mscarpiniti/PyMLBook/blob/master/"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>


## Slide presentations
This repository contains the slide presentations accompanying the book, available in the corresponding fold.
The slides have been designed as a *teaching and study companion* to the material presented in the book. They follow the organization and terminology of the corresponding chapters, summarizing the main concepts, equations, algorithms, and computational procedures in a form suitable for lectures, classroom discussion, and individual review. Book figures are omitted either to keep the presentations compact or because they are better understood in the context of the complete discussion provided in the text.

The slides may show selected code fragments when they are useful for explaining an algorithm or a programming concept. However, they deliberately **do not report the numerical results, plots, or other outputs produced by the code**. This is an intentional pedagogical choice.

> Running the code is an essential part of the learning process. It allows the reader to move from a passive understanding of an algorithm to a direct investigation of its behavior.


## License
The code in this repository, including all code samples in the notebooks listed above, is released under the [Apache License, Version 2.0](LICENSE). Read more at the [Open Source Initiative](https://opensource.org/license/apache-2.0).
