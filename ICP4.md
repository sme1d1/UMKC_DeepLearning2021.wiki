Scott McElfresh

# Python Lesson 4: Machine Learning with Scikit-Learn

a. This lesson was about what machine learning is and about what it is used for. Lesson 4 overviews multiple machine learning techniques and classification algorithms, as well as model evaluation. ICP 4 focused on Naïve Bayes and Support Vector Machines. 

b. Our objective was to answer the question 'Do you think we should keep the feature 'Sex' in regards to its correlation to our target 'Survived' in the Titanic use case and to implement two machine learning methods on the glass.csv data set:

1b. The first objective is to evaluate the correlation of the feature 'Sex' with regards to our target 'Survived' in the Titanic use case. I determined that we should definitely keep this feature because there is a high correlation between the feature and our target: if you were female you were much more likely to survive. 

1c. Implementation: I started by determining the total amount of males and females in our population set (Males: 577 and Female: 314), given as 0 for male and 1 for female in the 'Sex' column of our data set to put my results into some context. I used the pandas.DataFrame.corr method to compute pairwise correlation of the columns of my data and printed the results. Then I used the seaborn library's catplot method to plot 'Sex' vs 'Survived' with regards to the 'Pclass' column as a bar graph. 
![ICP4_1code](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP4/images/ICP4_1_code.PNG?raw=true "ICP4_1code")

Output: my program outputs both a correlation matrix and a bar plot showing the relationship of 'Sex' and our target 'Survived', as distributed by passenger class 'Pclass'.  
***
![ICP4_1a](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP4/images/ICP4_1_output.PNG?raw=true "ICP4_1a")
![ICP4_1b](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP4/images/ICP4_1_survived_mf.PNG?raw=true "ICP4_1b")

***
1d. [Video Link](https://)

1e. This was a good introduction to feature analysis and data visualization. I learned about both positive and negative correlation and how to assess the output of the correlation between data set features. For example: passenger class has a negative correlation to survival because as the class number raised, survival decreased (you were less likely to survive as a third class passenger than a second or first class). The most challenging part of this assignment was exploring the features of the libraries for correlation - the slides only show correlation through pivoting features against each other but there are better methods to do this. 

2b. The second objective was to implement the Naïve Bayes Classifier on the glass.csv dataset and to evaluate our model.

2c. Implementation: To implement the Naïve Bayes classifier, I first read the data and then separated it into a feature set (x) and target: 'Type' (y). I then used train_test_split with a defined random state to generate testing and training sets for my model. I employed Gaussian Naïve Bayes as my model and fit my training data to it. Following that, I predicted a target variable y (y_pred) based on our model and our test sample. As requested, I determined the model accuracy and created a classification report. After implemented both the Naïve Bayes and SVM on the data set, I went back and tested the data to determine if it had a normal distribution (it does) and if it is balanced (it isn't). 

***
![ICP4_2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP4/images/ICP4_2_code.PNG?raw=true "ICP4_2")
***

Output: my program outputs model accuracy and a correlation report. Because we have 
***
![ICP4_1a](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP4/images/ICP4_1_output.PNG?raw=true "ICP4_1a")
![ICP4_1b](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP4/images/ICP4_1_survived_mf.PNG?raw=true "ICP4_1b")

2d.[Video Link](https://)

2e. This program was my first experience with machine learning and data science overall. After learning how to prepare the data set and implement the model, I spent a lot of time this week learning about how Naïve Bayes acts and about its limitations. Naïve Bayes is based on the assumption of independent features but its highly likely that our dataset features are not completely independent (I think this resulted in this model being less accurate that SVM). 
***
3b. The objective for our third program was to use the Numpy library to create a vector of size 20 with random float values between 1 and 20. That vector was then to be reshaped into a 4 by 5 array and replace the maximum values of each row with zero without using a loop.

3c. Implementation: I created the vector of random floats using the np.random.uniform method and reshaped it to a 4,5 array with '.reshape' in a single line. I then used np.max to find the maximum values in each row. Next, I utilized np.in1d to create a 4 by 5 array of True False comparing the initial array and the max value array. Finally, I create a new array with the maximum values replaced with zero by using np.where. It uses the 'true/false' array as the condition to determine which values of the initial array to replace with zero.
![ICP3_3a](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP3/images/ICP3_3_code1.PNG?raw=true "ICP3_3a")
***
![ICP3_3](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP3/images/ICP3_3.PNG?raw=true "ICP3_3")

3d.[Video Link](https://youtu.be/MtyEnDyW7Nc)

3e. Numpy looks to be an incredibly powerful library with the capability to easily manipulate data. I learned who to generate vectors, reshape them into arrays, create zero-filled arrays, before some evaluations and conditional evaluations on data (min, max, greater than, etc.), and how to manipulate the data within arrays. Creating this program challenged me the most out of all the IPC programs (I thought it would be the easiest). The biggest issue I ran into was figuring out how to compare values in my arrays. Finding the max values was easy but I couldn't figure out how to compare the two arrays directly with np.where. My max value array was a different size than the initial array - this yielded other errors when trying to compare them directly with Numpy. Finding np.in1d in the documentation was key for my solution.






