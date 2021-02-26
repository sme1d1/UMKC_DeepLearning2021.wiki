Scott McElfresh

# Python Lesson 5: Linear Regression, Categorical to Numerical Data conversion, and Outlier removal

a. This lesson focused on Linear Regression models; it described how both simple and multiple explanatory variable forms of the model function. We learned about log transformation for skewed response variables, how to transform non-numeric features, and determining the correlation of variables.

b. Our objective was to eliminate outlier data for the Garage Area field of the House Prices dataset. Additionally, we were to perform Linear Regression on the Restaurant Revenue dataset and then fit the model to only the 5 highest correlated features and evaluate our results.

---

1b. The first objective deletes the outlier data of the Garage Area feature in the House Prices dataset and to plot the Garage Area vs Sale Price. 

1c. Implementation: to eliminate outlier data from the Garage Area field, I calculated Z-score by using a for loop, subtracted the mean value of 'GarageArea' from each value, and divided by the standard deviation. If that z-score was greater than 3 standard deviations, I added that value to an array 'outliers' and the index of that array to my 'outindex' array. These were printed as an output. Next, I plotted the data in a scatter graph. Finally, I created NumPy arrays from my data, removed the outliers using np.delete, and plotted my data.

![ICP5_1code](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP5/images/5_1_code.PNG?raw=true "ICP5_1code")

Output: My program outputs the outliers of GarageArea and the indices of those values. This allowed me to verify that the program was removing the specified values from the dataset. Additionally, it plots 'Garage Area' vs 'Sale Price' before and after the outlier data has been removed.
***
![ICP5_1plot1](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP5/images/5_1_plot1.PNG?raw=true "ICP5_1plot1")
![ICP5_1plot2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP5/images/5_1_plot2.PNG?raw=true "ICP5_1plot2")

***
1d. [Video Link]() #ADD VIDEO LINK

1e. This problem helped me brush the dust off some statistical knowledge that I haven't used in some time; mainly how to calculate Z-score to determine outliers. Outliers are by definition rare and removing them can distort your results because you're removing information that shows just how variable your data can be. Additionally, it seemed like an odd problem because outlier detection and elimination aren't mentioned in the lecture slides. The biggest challenge in this problem was determining what method of outlier removal to use as it wasn't specified - I chose z-score for its simplicity. 

***

2b. The second objective was to perform multiple regression on the 'Restaurant Revenue Prediction' dataset and evaluate our results using R^2 score and RMSE. 

2c. Implementation: To implement the linear regression on the restaurant dataset, I loaded the dataset and first checked the data for null values. No null elements were found, so next, I worked to transform categorical features into numerical ones. Instead of using sklearn's Label Encoder, I instead set the categorical features 'City Group' and 'Type' to pandas 'category' data-type and then used cat.codes to generate numerical codes for the features. Next, I checked if our response variable 'revenue' was skewed by creating a histogram plot of the data. It was skewed positively, so I made a log transformation on it with np.log.

After preparing the data, I split it into training and testing sets using train_test_split, apply the linear regression model, and then fit the data to the model. Next, I made a regression prediction via .predict on our testing data. With that, I was able to calculate an r2_score from our y_test data and y_pred prediction. Additionally, I calculated the root mean square error (RMSE) and plotted our results. Using the same z-score outlier removal method from problem one, I also removed revenue outliers and ran regression again to see if it improved the model evaluations. 


***
![ICP5_2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP5/images/5_2_code1.PNG?raw=true "ICP5_2")
![ICP5_2b](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP5/images/5_2_code2.PNG?raw=true "ICP5_2b")
***

Output: my program outputs R^2 and RMSE scores for the linear regression on the data set with and without revenue outliers removed. Additionally, it plots the data in scatter graphs and shows the skew in revenue before log transformation and distribution after the transformation. 
***
![ICP5_2out](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP5/images/5_2_output.PNG?raw=true "5_2out")
![ICP5_2out1](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP5/images/5_2_plot1.PNG?raw=true "5_2out1")
![ICP5_2out2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP5/images/5_2_plot2.PNG?raw=true "5_2out2")
![ICP5_2out3](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP5/images/5_2_skew_plot1.PNG?raw=true "5_2out3")
![ICP5_2out4](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP5/images/5_2_skew_plot2.PNG?raw=true "5_2out4")

2d.[Video Link](https://youtu.be/o3TjibaXE7g)

2e. This problem introduced me to the linear regression model and R^2 and RMSE evaluations. Additionally, I learned how to check for skewed response variables and how to correct for them with a log transformation. Implementation wasn't terribly challenging, but I think this data set isn't best suited for linear regression to make accurate predictions about it. The results of problem three indicate this even more so.
***

3b. The third objective was to find the top 5 correlated features to our target revenue and build a model on those features. Then we use R^2 and RMSE scores to evaluate the model and compare them to our results in problem 2.

3c. Implementation: To start, I transformed categorical data to numerical data as I did in problem 2. The correlation of features-to-revenue was determined using the .corr method. The data set was filtered to only include the top 5 most correlated features and log transformation was performed on revenue. Again, a testing and training set of data created and a linear regression model was made. I plotted the resulting predictions against the test data after the data was fit against the model. Again, RMSE and R^2 were calculated. As in problem 2, I evaluated the data with and without outliers removed. 

***
![ICP5_3](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP5/images/5_3_code1.PNG?raw=true "ICP5_3")
![ICP5_3b](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP5/images/5_3_code2.PNG?raw=true "ICP5_3b")
***

Output: my program outputs the highest positively and negatively correlated features to revenue. It also scatter-plots of prediction vs test data for revenue with and without outliers removed. Additionally, I performed linear regression against a model with only the top three correlated features and made a pivot table of the more correlated feature 'P2'. I performed the same analysis on the other features with correlation to revenue and none of them show a linear relationship. As the model is reduced to more correlated features, RMSE lowers and R^2 rises (prediction and model fit improves over problem 2). Only when the most correlated features are modeled and outliers eliminated, does R^2 become positive (albeit small). This shows that our chosen model is a poor fit for our data and does not produce accurate predictions. The low levels of correlation and pivot tables also support this evaluation. 

***
![ICP5_3plot1](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP5/images/5_3_plot1.PNG?raw=true "ICP5_3plot1")
![ICP5_3plot2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP5/images/5_3_plot2.PNG?raw=true "ICP5_3plot2")
***
Pivot Table of highest positively correlated feature P2 to revenue.
![ICP5_3plot4](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP5/images/5_3_plot4.PNG?raw=true "ICP5_3plot4")


3d.[Video Link](https://youtu.be/tmJdKCyy60I)

3e. Prior to this problem, I'd been using heatmaps as a way to determine correlation, but printing the .corr results directly proves to be more accurate and quicker. The results of this problem show the obvious - creating a model based on features with higher correlation to a response variable, creates a better fitting model. I did learn a lot about how R^2 evaluation while working on these problems. I wish our data set aligned more with the model we were using though. I didn't face any challenges completing this problem - it was just an refinement of the second problem.





