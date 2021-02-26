Scott McElfresh

# K-Means Clustering using and Dimension reduction using PCA

a. This lesson focused K-Means Clustering. K-means clustering is a way of categorizing data into cluster groups through mean distance calculation of centroids and cluster centers. We learned about how to apply the method to a data set, replace null values with average values in the data set, scale our data, and to apply principal component analysis. 

b. Our objective was to apply k-means clustering to a data set, then scale the data and apply the method, followed by applying PCA with K-Means clustering. After each method implementation, a silhouette score was to be calculated.

---

1b. The first objective was to remove nulls from our data set by replacing them with the mean value for those features. We were to apply the elbow method to find a good number of cluster for the algorithm and then calculate a silhouette score with that cluster amount. 

1c. Implementation: I loaded requisite libraries and then created my data frame from the .csv file. Next I displayed to amount of nulls in the data set and then used the pandas .fillna method to replace the null values with the mean value for both features with null data. I eliminated the categorical data 'CUST_ID' because it isn't relevant to the classification. I then defined two arrays: one for holding the sums of squared distances of the data samples to their nearest cluster centers. The other was for silhouette scores which is a ratio of how data point fits its cluster as compared to the nearest other cluster. I also declare two variable so I can easily adjust the number to centroids being used in the K-Means calculations. After setting up a dictionary with my keyword arguments for K-means, I use a loop to create the k-means model with a range of cluster amounts and fit my data to the model. In each loop iteration, an array is updated with the inertia (sum of squared distances of samples to nearest cluster). I run another loop after but calculating silhouette score and updated the silhouette score array. Next I create a plot for both of my generated arrays. In addition to looking at the elbow plot, I employed a library with a method for determining the elbow (good number of clusters) to help validate my assessment of the graph. Finally, I calculate the silhouette score for the elbow method determined amount of clusters. 

![ICP6_1code1](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/IPC6/images/ICP_6_1_code_1.PNG?raw=true "ICP6_1code1")
![ICP6_1code2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/IPC6/images/ICP_6_1_code_2.PNG?raw=true "ICP6_1code2")

Output: My program outputs the features with null values. The number of clusters to use as determined by the elbow method and the silhouette score for the model using that amount of clusters. It also outputs two plots. The first shows our inertias compared to our cluster amounts so we can use the elbow method to find a good amount of clusters to use. The second plot shows our silhouette score compared the the number of clusters. The two don't necessarily correspond: the amount of clusters determined from the elbow method does not necessarily lend to the highest silhouette score. Additionally the amount of clusters, as determined by the elbow method, can change based on the number of random centroids we're generating. 
***
![ICP6_1output](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/IPC6/images/ICP_6_1_output.PNG?raw=true "ICP61_output")
![ICP6_1plot1](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/IPC6/images/ICP_6_1_plot1.PNG?raw=true "ICP6_1plot1")
![ICP6_1plot2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/IPC6/images/ICP_6_1_plot2.PNG?raw=true "ICP6_1plot2")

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





