Scott McElfresh

# K-Means Clustering using and Dimension reduction using PCA

a. This lesson focused K-Means Clustering. K-means clustering is a way of categorizing data into cluster groups through mean distance calculation of centroids and cluster centers. We learned about how to apply the method to a data set, replace null values with average values in the data set, scale our data, and to apply principal component analysis. 

b. Our objective was to apply k-means clustering to a data set, then scale the data and apply the method, followed by applying PCA with K-Means clustering. After each method implementation, a silhouette score was to be calculated.

---

1b. The first objective was to remove nulls from our data set by replacing them with the mean value for those features. We were to apply the elbow method to find a good number of cluster for the algorithm and then calculate a silhouette score with that cluster amount. 

1c. Implementation: I loaded requisite libraries and then created my data frame from the .csv file. Next I displayed to amount of nulls in the data set and then used the pandas .fillna method to replace the null values with the mean value for both features with null data. I eliminated the categorical data 'CUST_ID' because it isn't relevant to the classification. I then defined two arrays: one for holding the sums of squared distances of the data samples to their nearest cluster centers. The other was for silhouette scores which is a ratio of how data point fits its cluster as compared to the nearest other cluster. I also declare two variable so I can easily adjust the number to centroids being used in the K-Means calculations. After setting up a dictionary with my keyword arguments for K-means, I use a loop to create the k-means model with a range of cluster amounts and fit my data to the model. In each loop iteration, an array is updated with the inertia (sum of squared distances of samples to nearest cluster). I run another loop after but calculating silhouette score and updated the silhouette score array. Next I create a plot for both of my generated arrays. In addition to looking at the elbow plot, I employed a library with a method for determining the elbow (good number of clusters) to help validate my assessment of the graph. Finally, I calculate the silhouette score for the elbow method determined amount of clusters. 

![ICP6_1code1](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/IPC6/images/ICP_6_1_code_1.PNG?raw=true "ICP6_1code1")
![ICP6_1code2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/IPC6/images/ICP_6_1_code_2.PNG?raw=true "ICP6_1code2")

Output: My program outputs the features with null values. The number of clusters to use as determined by the elbow method and the silhouette score for the model using that amount of clusters (In this case 3 clusters, based from 10 initial random centroids). It also outputs two plots. The first shows our inertias compared to our cluster amounts so we can use the elbow method to find a good amount of clusters to use. The second plot shows our silhouette score compared the the number of clusters. The two don't necessarily correspond: the amount of clusters determined from the elbow method does not necessarily lend to the highest silhouette score. Additionally the amount of clusters, as determined by the elbow method, can change based on the number of random centroids we're generating. 
***
![ICP6_1output](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/IPC6/images/ICP_6_1_output.PNG?raw=true "ICP61_output")
![ICP6_1plot1](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/IPC6/images/ICP_6_1_plot1.PNG?raw=true "ICP6_1plot1")
![ICP6_1plot2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/IPC6/images/ICP_6_1_plot2.PNG?raw=true "ICP6_1plot2")

***
1d. [Video Link](https://youtu.be/kc_7QrJK13s)

1e. I learned about K-Means clustering while trying to implement this problem. Less from the problem itself, but more in attempt to understand the arguments of the model that I was applying. It wasn't necessarily challenging, but I think the fact that the data set doesn't lend itself to clustering well made this more challenging to understand.

***

2b. The second objective was to apply feature scaling, apply KMeans on the scaled data, and then calculate silhouette score. If it improves, we should justify why.

2c. Implementation: The data is prepared in the same way as in part 1, but in part 2, I'm employing the standard scaler on my data. As in part 1, nulls are removed and the categorical 'CUST_ID' is dropped. To determine the type of scaler to use, I find plotted a feature to see if we had a normalized distribution of data (I was checking to see if MinMaxScaler would be more suited to our data set). We have skewed features in the data set so I use Standard Scaler. There are also to outliers in the data set, which Standard Scaler doesn't accommodate for, but it was the best choice overall. After the scaler was selected, the data was fit to the scaler, and a new data-frame was created from the transformed data. I then applied K-Means to this scaled data and created the same plots as in part 1. 

***
![ICP6_2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/IPC6/images/ICP_6_2_code_1.PNG?raw=true "ICP6_2")
![ICP6_2b](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/IPC6/images/ICP_6_2_code_2.PNG?raw=true "ICP6_2b")
***

Output: my program outputs the amount of clusters to use (now 4 clusters from 10 initialized random centroids), the inertia and silhouette score plots, and the silhouette score for 4 clusters. Silhouette score actually goes down, but we're essentially comparing apples to oranges against the evaluation in part 1. Our model weights have changed and now are more representative of the data - we can only expect the silhouette score to change. Not only from the new amount of clusters we're calculating it from but from the scaled data. 
***

![ICP6_2output](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/IPC6/images/ICP_6_2_output.PNG?raw=true "ICP62_output")
![ICP6_2plot1](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/IPC6/images/ICP_6_2_plot1.PNG?raw=true "ICP6_2plot1")
![ICP6_2plot2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/IPC6/images/ICP_6_2_plot2.PNG?raw=true "ICP6_2plot2")
![ICP6_2plot2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/IPC6/images/ICP_6_2_plot3.PNG?raw=true "ICP6_2plot3")

2d.[Video Link](https://youtu.be/4laOpec8BxA) - Part 2 and 3 combined.

2e. This problem showed the value in scaling my data and I researched multiple scaling techniques and their application. Again there wasn't much of a challenge, but I felt like the question regarding the silhouette score was misleading. In part one, we're effectively feeding the model bad data because it the data hasn't been scaled and the model weights are skewed. So the model evaluation is irrelevant because the data hasn't been prepared to get meaningful results. 
***

3b. The third object was to apply PCA on our scaled data and again to perform a silhouette score evaluation. We were then to plot the data. 

3c. Implementation: The only difference in implementation from part two, is the application of principal component analysis to our scaled data. after 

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





