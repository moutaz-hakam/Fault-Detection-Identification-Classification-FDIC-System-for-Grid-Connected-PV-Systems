# Fault Detection Identification & Classification (FDIC) System For Grid-Connected PV Systems
This repository includes the files and codes written to create, train, and evaluate several machine learning-based FDIC system designs. They are related to a research paper titled:  A Three-Stage Fault Diagnosis Framework for Grid-Connected Photovoltaic Systems: Machine versus Deep Learning Approaches, authored by Dr. Majd G. Batarseh, Sandy Y. Miguel, Moutaz H. Abushabab, and Mayar B. Alkhawajah. The purpose of creating this repository is to make the codes used to implement the methodology explained in the research paper available for everyone for all purposes.

The repository includes two python files to preprocess the two datasets used in this study:
1- NIST Dataset Preprocessing.py
2- Simulink Dataset Preprocessing.py

The datasets have to be downloaded by the beneficiaries of this repository externally (Explained down). 

Two other Python files are included to create and train Model 1, the deep learning model, on both datasets:
1- Model 1 Training on the NIST Dataset.py
2- Model 1 Training on the Simulink Dataset.py

For Model 2, the classical ML Model, two additional Python files have been included:
1- Model 2 Training on the NIST Dataset.py
2- Model 2 Training on the Simulink Dataset.py

For implementation of the methodology of determining the thresholds for the detection processes, two Jupyter Notebook files are included:
1- NIST Threshold Plots.ipynb
2- Simulink Threshold Plots.ipynb

For final comprehensive evaluation of both model pipelines, two Jupyter Notebook files are included:
1- Models Testing NIST.ipynb
2- Models Testing Simulink.ipynb


The following steps have to be followed for downloading the datasets, and setting up the environment:
1- Download the folder "FDIC System Files" included in this repository into yoour PC.
2- Inside the folder "FDIC System Files" create three sub-folders and name them: "Figures", "Data", "Models".
3- For both sub-folder "Data" and "Models", create two additional sub-folders and name them: "NIST" and "Simulink".
4- Go to the website of the American National Institute of Standards and Technology, specifically this [link](https://pvdata.nist.gov/), and bulk download their dataset choosing the year 2017, and the dataset whose instances are measure at 1 second intervals.
5- After downloading the NIST dataset, A compressed file named "onesec-Ground-2017.zip". Its contents has to be extracted and saved into a folder named: "onesec-Ground-2017", and moved into the sub-folder "NIST" inside the sub-folder "Data".
6- Download the contents of the folder "Simulink Dataset" in this repository, the two .xlsx files, and store them inside the sub-folder "Simulink" inside the sub-folder "Data".
7- The order at which the files are run is very important as doing otherwise will lead to runtime errors, and because th results of running some files are needed to run other files like the threshold values. The order is shown below:

  1- Run the files "NIST Dataset Preprocessing.py", and "Simulink Dataset Preprocessing.py".
  2- Run the files "Model 1 Training on the NIST Dataset.py", "Model 1 Training on the Simulink Dataset.py", "Model 2 Training on the NIST Dataset.py", and "Model 2 Training on the Simulink Dataset.py".
  3- Run the files "NIST Threshold Plots.ipynb", and "Simulink Threshold Plots.ipynb".
  4- Run the files "Models Testing NIST.ipynb", and "Models Testing Simulink.ipynb".
