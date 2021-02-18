Scott McElfresh

# Python Lesson 5: Linear Regression, Categorical to Numerical Data conversion, and Outlier removal

a. This lesson focused on Linear Regression models; it described how both simple and multiple explanatory variable forms of the models function. We learned about log transformation for skewed response variables, how to transform non-numeric features, and determining correlation of variables.

b. Our objective was to eliminate outlier data for the Garage Area field of the House Prices dataset. Additionally we were to perform Linear Regression on the Restaurant Revenue dataset and then fit model to only the 5 highest correlated features and evaluate our results.

---

1b. The first objective delete the outlier data of the Garage Area feature in the House Prices dataset and to plot the Garage Area vs Sale Price. 

1c. Implementation: to eliminate outlier data from the Garage Area field, I calculate Z-score by using a for loop and substracting the mean value of 'GarageArea' from each value and dividing by the standard deviation. If that z-score is greater than 3 standard deviations, I add that value to an array 'outliers' and the index of that array to my 'outindex' array. These are printed as an output. Next I plot the data in a scatter graph. Finally, I create NumPy arrays from my data, remove the outliers using np.delete, and plot my data.

![ICP5_1code](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP5/images/5_1_code.PNG?raw=true "ICP5_1code")

Output: My program outputs the outliers of GarageArea and the indices of those value. This allowed me to verify that I the program was removing the specified values from the dataset. Additionally, it plots 'Garage Area' vs 'Sale Price' before and after the outlier data has been removed.
***
![ICP5_1plot1](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP5/images/5_1_plot1.PNG?raw=true "ICP5_1plot1")
![ICP5_1plot2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP5/images/5_1_plot2.PNG?raw=true "ICP5_1plot2")

***
1d. [Video Link]() #ADD VIDEO LINK

1e. This was a good introduction to feature analysis and data visualization. I learned about both positive and negative correlation and how to assess the output of the correlation between data set features. For example; passenger class has a negative correlation to survival because as the class number raised, survival decreased (you were less likely to survive as a third-class passenger than a second or first class). The most challenging part of this assignment was exploring the features of the libraries for correlation - the slides only show correlation through pivoting features against each other but there are better methods to do this. 

***

2b. The second objective was to implement the Naïve Bayes Classifier on the glass.csv dataset and to evaluate our model.

2c. Implementation: To implement the Naïve Bayes classifier, I first read the data and then separated it into a feature set (x) and target: 'Type' (y). I then used train_test_split with a defined random state to generate testing and training sets for my model. I employed Gaussian Naïve Bayes as my model and fit my training data to it. Following that, I predicted a target variable y (y_pred) based on our model and our test sample. As requested, I determined the model accuracy and created a classification report. After implemented both the Naïve Bayes and SVM on the data set, I went back and tested the data to determine if it had a normal distribution (it does) and if it is balanced (it isn't). 

***
![ICP4_2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP4/images/icp4_2_code.PNG?raw=true "ICP4_2")
***

Output: my program outputs model accuracy and a correlation report. 
***
![ICP4_2out](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP4/images/icp4_2_output.PNG?raw=true "ICP4_2out")


2d.[Video Link](https://youtu.be/i71QBpMzwCs)

2e. This program was my first experience with machine learning and data science overall. After learning how to prepare the data set and implement the model, I spent a lot of time this week learning about how Naïve Bayes acts and about its limitations. Naïve Bayes is based on the assumption of independent features but it is highly likely that our dataset features are not completely independent (I think this resulted in this model being less accurate than SVM). 
***
3b. The third objective was to implement the Linear Support Vector Classifier on the glass.csv dataset and to evaluate our model.



3c. Implementation: To implement the Linear Support Vector Classifier, I first read the data and then separated it into a feature set (x) and target: 'Type' (y). I then used train_test_split with a defined random state to generate testing and training sets for my model. I employed the Support Vector Classifier with the linear kernel as my model and fit my training data to it. Following that, I predicted a target variable y (y_pred) based on our model and our test sample. As requested, I determined the model accuracy and created a classification report. Additionally, I plotted the distribution of 'Type' in our training data and showed that it is unbalanced. The majority of the data consists of Type 1 and Type 2. 

***
![ICP4_3](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP4/images/icp4_3_code.PNG?raw=true "ICP4_3")
***

Output: my program outputs model accuracy, a correlation report, and training set Type distribution. The Type distribution was performed to help me evaluate the results of my models. 
***
![ICP4_3out](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP4/images/icp4_3_output.PNG?raw=true "ICP4_3out")
![ImbalancedData](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP4/images/imbalanceddata.PNG?raw=true "Imbalanced Data")


3d.[Video Link](https://youtu.be/EYWXlqkmw2M)

3e. Implementing SVC works the same as GNB apart from specifying the additional kernel parameter. I experimented with other kernels to see if I could find a better fit for our data but linear yielded the best result apart from a polynomial model that was overfitted. Again, I spent the majority of my time on this assignment learning about Support Vector Classification as opposed to the implementation of it. This wasn't necessarily challenging apart from trying to visualize higher dimension sorting but was time-consuming. 

**SVC was the algorithm that had better accuracy. Initially, I expected Naïve Bayes to be a more product more accurate prediction but SVC ended up being better suited for our data. Again, this is probably due to Naïve Bayes assumption's that features are independent and that our data was numerical. GNB performs better with categorical data. I tried removing highly negatively correlated features but then the data no longer had a Gaussian distribution and GNB performed even worse. Ultimately the model which produced more accurate predictions was based on linear separation (SVC) than through Naïve Bayes classification.**

***
![GlassFeatures](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP4/images/glassfeatures.PNG?raw=true "Glass Feature Heat Graph")

Chart I created to determine feature correlation in the glass data set.






