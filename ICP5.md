Scott McElfresh

# Python Lesson 5: Linear Regression, Categorical to Numerical Data conversion, and Outlier removal

a. This lesson focused on Linear Regression models; it described how both simple and multiple explanatory variable forms of the models function. We learned about log transformation for skewed response variables, how to transform non-numeric features, and determining correlation of variables.

b. Our objective was to eliminate outlier data for the Garage Area field of the House Prices dataset. Additionally we were to perform Linear Regression on the Restaurant Revenue dataset and then fit model to only the 5 highest correlated features and evaluate our results.

---

1b. The first objective delete the outlier data of the Garage Area feature in the House Prices dataset and to plot the Garage Area vs Sale Price. 

1c. Implementation: to eliminate outlier data from the Garage Area field, I calculated Z-score by using a for loop, substracted the mean value of 'GarageArea' from each value and divided by the standard deviation. If that z-score was greater than 3 standard deviations, I added that value to an array 'outliers' and the index of that array to my 'outindex' array. These were printed as an output. Next I plotted the data in a scatter graph. Finally, I created NumPy arrays from my data, removed the outliers using np.delete, and plotted my data.

![ICP5_1code](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP5/images/5_1_code.PNG?raw=true "ICP5_1code")

Output: My program outputs the outliers of GarageArea and the indices of those value. This allowed me to verify that I the program was removing the specified values from the dataset. Additionally, it plots 'Garage Area' vs 'Sale Price' before and after the outlier data has been removed.
***
![ICP5_1plot1](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP5/images/5_1_plot1.PNG?raw=true "ICP5_1plot1")
![ICP5_1plot2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP5/images/5_1_plot2.PNG?raw=true "ICP5_1plot2")

***
1d. [Video Link]() #ADD VIDEO LINK

1e. This problem helped me brush the dust off some statistical knowledge that I haven't used in sometime; mainly how to calculate Z-score to determine outliers. Outliers are by definition rare and removing them can distorts your results because you're removing information that shows just how variable your data can be. Additionally, it seemed like an odd problem because outlier detection and elimination isn't mentioned in the lecture slides. The biggest challenge in this problem was determining what method of outlier removal to use as it wasn't specified - I chose z-score for its simplicity. 

***

2b. The second objective was to perform multiple regression on the 'Restaurant Revenue Prediction' dataset. 

2c. Implementation: To implement the linear regression on the restaurant dataset, I loaded dataset and first checked the data for null values. No null elements were found, so next I worked to transform categorical features to numerical ones. Instead of using sklearn's Label Encoder, I instead set the categorical features 'City Group' and 'Type' to pandas 'category' data-type and then used cat.codes to generate numerical codes for the features. Next, I checked if our response variable 'revenue' was skewed by creating a histogram plot of the data. It was skewed positively, so I made a log transformation on it with np.log.

After preparing the data, I split it in to training and testing sets using train_test_split, apply the linear regression model, and then fit the data to the model. Next I made a regression prediction via .predict on our testing data. With that I was able to calculate an r2_score from our y_test data and y_pred prediction. Additionally I calculated the root mean square error (RMSE) and plotted our results. Using the same z-score outlier removal method from problem one, I also removed revenue outliers and ran regression again to see if it improved the model evaluations. 


***
![ICP5_2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP5/images/5_2_code1.PNG?raw=true "ICP5_2")
![ICP5_2b](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP5/images/5_2_code2.PNG?raw=true "ICP5_2b")
***

Output: my program outputs R^2 and RMSE scores for the linear regression on the data set with and without revenue outliers removed. Additionally it plots the data in scatter graphs and shows the skew in revenue before log transformation and distribution after the transformation. 
***
![ICP5_2out](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP5/images/5_2_output.PNG?raw=true "5_2out")
![ICP5_2out1](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP5/images/5_2_plot1.PNG?raw=true "5_2out1")
![ICP5_2out2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP5/images/5_2_plot2.PNG?raw=true "5_2out2")
![ICP5_2out3](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP5/images/5_2_skew_plot1.PNG?raw=true "5_2out3")
![ICP5_2out4](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP5/images/5_2_skew_plot2.PNG?raw=true "5_2out4")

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






