Scott McElfresh

# K-Means Clustering using and Dimension reduction using PCA

a. This lesson focused K-Means Clustering. K-means clustering is a way of categorizing data into cluster groups through mean distance calculation of centroids and cluster centers. We learned about how to apply the method to a data set, replace null values with average values in the data set, scale our data, and to apply principal component analysis. 

b. Our objective was to apply k-means clustering to a data set, then scale the data and apply the method, followed by applying PCA with K-Means clustering. After each method implementation, a silhouette score was to be calculated.

---

1b. The first objective was to remove nulls from our data set by replacing them with the mean value for those features. We were to apply the elbow method to find a good number of cluster for the algorithm and then calculate a silhouette score with that cluster amount. 

1c. Implementation: I loaded requisite libraries and then created my data frame from the .csv file. Next I displayed to amount of nulls in the data set and then used the pandas .fillna method to replace the null values with the mean value for both features with null data. I eliminated the categorical data 'CUST_ID' because it isn't relevant to the classification. I then defined two arrays: one for holding the sums of squared distances of the data samples to their nearest cluster centers. The other was for silhouette scores which is a ratio of how data point fits its cluster as compared to the nearest other cluster. I also declare two variable so I can easily adjust the number to centroids being used in the K-Means calculations. After setting up a dictionary with my keyword arguments for K-means, I use a loop to create the k-means model with a range of cluster amounts and fit my data to the model. In each loop iteration, an array is updated with the inertia (sum of squared distances of samples to nearest cluster). I run another loop after but calculating silhouette score and updated the silhouette score array. Next I create a plot for both of my generated arrays. In addition to looking at the elbow plot, I employed a library with a method for determining the elbow (good number of clusters) to help validate my assessment of the graph. Finally, I calculate the silhouette score for the elbow method determined amount of clusters. 

![ICP6_1code1](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP6/images/ICP_6_1_code_1.PNG?raw=true "ICP6_1code1")
![ICP6_1code2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP6/images/ICP_6_1_code_2.PNG?raw=true "ICP6_1code2")

Output: My program outputs the features with null values. The number of clusters to use as determined by the elbow method and the silhouette score for the model using that amount of clusters (In this case 3 clusters, based from 10 initial random centroids). It also outputs two plots. The first shows our inertias compared to our cluster amounts so we can use the elbow method to find a good amount of clusters to use. The second plot shows our silhouette score compared the the number of clusters. The two don't necessarily correspond: the amount of clusters determined from the elbow method does not necessarily lend to the highest silhouette score. Additionally the amount of clusters, as determined by the elbow method, can change based on the number of random centroids we're generating. 
***
![ICP6_1output](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP6/images/ICP_6_1_output.PNG?raw=true "ICP61_output")
![ICP6_1plot1](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP6/images/ICP_6_1_plot1.PNG?raw=true "ICP6_1plot1")
![ICP6_1plot2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP6/images/ICP_6_1_plot2.PNG?raw=true "ICP6_1plot2")

***
1d. [Video Link](https://youtu.be/kc_7QrJK13s)

1e. I learned about K-Means clustering while trying to implement this problem. Less from the problem itself, but more in attempt to understand the arguments of the model that I was applying. It wasn't necessarily challenging, but I think the fact that the data set doesn't lend itself to clustering well made this more challenging to understand.

***

2b. The second objective was to apply feature scaling, apply KMeans on the scaled data, and then calculate silhouette score. If it improves, we should justify why.

2c. Implementation: The data is prepared in the same way as in part 1, but in part 2, I'm employing the standard scaler on my data. As in part 1, nulls are removed and the categorical 'CUST_ID' is dropped. To determine the type of scaler to use, I find plotted a feature to see if we had a normalized distribution of data (I was checking to see if MinMaxScaler would be more suited to our data set). We have skewed features in the data set so I use Standard Scaler. There are also to outliers in the data set, which Standard Scaler doesn't accommodate for, but it was the best choice overall. After the scaler was selected, the data was fit to the scaler, and a new data-frame was created from the transformed data. I then applied K-Means to this scaled data and created the same plots as in part 1. 

***
![ICP6_2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP6/images/ICP_6_2_code_1.PNG?raw=true "ICP6_2")
![ICP6_2b](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP6/images/ICP_6_2_code_2.PNG?raw=true "ICP6_2b")
***

Output: my program outputs the amount of clusters to use (now 4 clusters from 10 initialized random centroids), the inertia and silhouette score plots, and the silhouette score for 4 clusters. Silhouette score actually goes down, but we're essentially comparing apples to oranges against the evaluation in part 1. Our model weights have changed and now are more representative of the data - we can only expect the silhouette score to change. Not only from the new amount of clusters we're calculating it from but from the scaled data. 
***

![ICP6_2output](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP6/images/ICP_6_2_output.PNG?raw=true "ICP62_output")
![ICP6_2plot1](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP6/images/ICP_6_2_plot1.PNG?raw=true "ICP6_2plot1")
![ICP6_2plot2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP6/images/ICP_6_2_plot2.PNG?raw=true "ICP6_2plot2")
![ICP6_2plot2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP6/images/ICP_6_2_plot3.PNG?raw=true "ICP6_2plot3")

2d.[Video Link](https://youtu.be/4laOpec8BxA) - Part 2 and 3 combined.

2e. This problem showed the value in scaling my data and I researched multiple scaling techniques and their application. Again there wasn't much of a challenge, but I felt like the question regarding the silhouette score was misleading. In part one, we're effectively feeding the model bad data because it the data hasn't been scaled and the model weights are skewed. So the model evaluation is irrelevant because the data hasn't been prepared to get meaningful results. 
***

3b. The third object was to apply PCA on our scaled data and again to perform a silhouette score evaluation. We were then to plot the data. 

3c. Implementation: The only difference in implementation from part two, is the application of principal component analysis to our scaled data. Again I utilized the elbow finder (clusters were determined to be 4 with 10 initialized clusters). After creating our model and fitting our new data frame (scaled with PCA applied) to it, I calculated and printed silhouette score. To plot our data, I plotted the two PCA features against each other using a to loop scatter plot each point within each cluster. Additionally, I created a scree plot to show the variance ratio of our two principal components.
***
![ICP6_3](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP6/images/ICP_6_3_code_1.PNG?raw=true "ICP6_3")
![ICP6_3b](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP6/images/ICP_6_3_code_1.PNG?raw=true "ICP6_3b")
***

Output: The program outputs the number of clusters we're categorizing the data to, our silhouette score for the model with those clusters, and a scatter plot of the PCA features. Our first PCA feature has a higher variance and that can be seen in the wider distribution on the x axis. I also made a scree plot of our PCA features: We're retaining about 47% of our variance with only two components. Contributions from other components drop off sharply as shown in my second scree plot. 

***
![ICP6_3output](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP6/images/ICP_6_3_output.PNG?raw=true "ICP6_3output")
![ICP6_3plot1](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP6/images/ICP_6_3_plot1.PNG?raw=true "ICP6_3plot1")
![ICP6_3plot2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP6/images/ICP_6_3_plot2.PNG?raw=true "ICP6_3plot2")
![ICP6_3plot3](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP6/images/ICP6_3_screeplot_4pca.PNG?raw=true "ICP6_3plot3")

***

3e. I learned about how valuable PCA can be by researching (and you can see a direct result in model evaluation). The dataset being ill-suited for K-means clustering made early results difficult to asses. Without a PCA scatter plot I would haven't had a clear understanding of how clusters were being determined or the results of the silhouette score. Yet again, the data set provided made learning more challenging. 






