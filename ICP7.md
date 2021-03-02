Scott McElfresh

# Natural Language Processing in Python

a. This lesson was about using the NLTK libraries to perform natural language processing (NLP) on data. We learning about multiple techniques including: stemming, tokenization, n-grams, lemmatization, named entity recognition, and parts of speech tagging. 

b. Our objective for was to use the provided source code and change the classifier and tfidf vectorizer parameters to see how our accuracy changed on the data set. After that we were to write a program that web-scraped text from a wiki-page and then apply multiple NLP techniques on the data. 

---

1b. The first objective was to change the Multinomial NB classifier to a SVM/SVC classifier and see how accuracy was affected. Additionally we were to set our tfidf vectorization parameter to use bigrams and then use a stop words argument, checking how accuracy was affected with each change.

1c. Implementation: To start I ran the source code to get an initial accuracy.

![ICP7_output1](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP7/images/ICP7_output1.PNG?raw=true "ICP7_output1")

Next I changed the replaced the MultinomialNB classifier with LinearSVC and imported the LinearSVC method from the sklearn.svm library. 

![ICP7_output2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP7/images/ICP7_output2.PNG?raw=true "ICP7_output2")

Afterwards, I set the TfidfVectorizer ngram_range argument to (1,2) to use Unigrams and Bigrams (the assignment listed TfidfVectorizer(ngram_range=(1,2)) but said to use bigrams, so I assume it meant to use Unigrams and Bigrams). 

![ICP7_output3](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP7/images/ICP7_output3.PNG?raw=true "ICP7_output3")

Finally the fidf vectorizer argument stop_words='english' was added.

![ICP7_output4](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP7/images/ICP7_output4.PNG?raw=true "ICP7_output4")

Output: Accuracy improved with the change in classifier and ngram range, but went down with the addition of the stop words argument. It is curious as to why our accuracy dropped .12% but it such a negligible decrease, I think the performance increase from eliminating the stop words is preferential. 

***
1d. [Video Link]()

1e. This problem taught me the benefits of preprocessing or data to enhance the performance of our text classification model. There wasn't any challenge except that some of the language in the question was ambiguous; the assignment says to use the right modules from NLTK and then asks us to us SVM. NLTK has an SVM module that is depreciated so that confused me at first. Additionally saying to use bigrams but then writing code for both bigrams and unigrams could be misleading. 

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
![ICP6_3plot3](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP6/images/IPC6_3_screeplot_4pca.PNG?raw=true "ICP6_3plot3")

***

3e. I learned about how valuable PCA can be by researching (and you can see a direct result in model evaluation). The dataset being ill-suited for K-means clustering made early results difficult to asses. Without a PCA scatter plot I would haven't had a clear understanding of how clusters were being determined or the results of the silhouette score. Yet again, the data set provided made learning more challenging. 






