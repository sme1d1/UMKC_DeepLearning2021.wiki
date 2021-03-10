Scott McElfresh

# Keras for Deep Learning Research

a. This lesson was about what Deep Learning is and its uses. We focused primarily on the implementation of sequential neural networks.

b. Our objective was to create a neural network for a diabetes and breast cancer dataset. We were to adjust the amount of deep layers and normalize our data to see how both would affect model accuracy. 

---

1b. The first objective was to train a neural network on the diabetes dataset and change the amount of Deep Layers to see how accuracy was affected.

1c. Implementation: To start I separated the dataset into a response variable and feature set (the code from the slides had to be modified as it yielded errors). Running the dataset without scaling yielded odd validation results, so I also scaled the dataset using sklearn StandardScaler. 

![8_1_fewlayers_code](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP8/images/8_1_fewlayers_code.PNG?raw=true "8_1_fewlayers_code")

Using only one hidden layer resulted in the following:

![8_1_fewlayers_output](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP8/images/8_1_fewlayers_output.PNG?raw=true "8_1_fewlayers_output")

Output: Plotting the training model's loss vs a validation set's loss shows that the model starts to overfit at around 20 epochs. At this inflection point, the validation loss starts to rise while the model's loss continues to decrease. At the same point on my plot of model and validation accuracy per epoch, we see results of around 77%. 

![8_1_fewlayers_loss_plot](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP8/images/8_1_fewlayers_loss_plot.PNG?raw=true "8_1_fewlayers_loss_plot")

![8_1_fewlayers_accuracy_plot](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP8/images/8_1_fewlayers_accuracy_plot.PNG?raw=true "8_1_fewlayers_accuracy_plot")

***

As requested, I added hidden layers to the neural network to see how accuracy was affected.

![8_1_manylayers_code](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP8/images/8_1_manylayers_code.PNG?raw=true "8_1_manylayers_code")

This resulted in the following output:

![8_1_output](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP8/images/8_1_output.PNG?raw=true "8_1_output")

![8_1_manylayers_loss_plot](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP8/images/8_1_manylayers_loss_plot.PNG?raw=true "8_1_manylayers_loss_plot")

![8_1_manylayers_accuracy_plot](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP8/images/8_1_manylayers_accuracy_plot.PNG?raw=true "8_1_manylayers_accuracy_plot")

The plots show that with more dense hidden layers, the model is overfitting much sooner (around 5 epochs) and we actually have a decrease in validation accuracy. Model accuracy increases but this is really just a result of overfitting. With enough layers and epochs, our accuracy would rise to 100% but this would just be fitting noise. At the inflection point, we have around the same accuracy as we did with fewer layers. 

***
1d. [Video Link]()

1e. This problem taught me the difference between predicted model accuracy and actual model accuracy using a validation set. Hidden layers must be assigned appropriately to the given data set to actually improve the neural net performance. As shown in previous assignments, data must be scaled appropriately for results to be meaningful due to correct feature weighting. 
***

2b. The objective of our second problem was to web-scrape the text contents of the Google wiki page to a text file: input.txt. Then we were to apply the natural language processing methods of stemming, lemmatization, tokenization, parts of speech, named entity recognition, and the creation of trigrams. 

***

2c. Implementation: 
To start, I imported requests and Beautiful soup so I could use requests.get to download the contents of http://en.wikipedia.org/wiki/Google. Next I created input.txt with the append argument so it could be written to and encoded it as utf-8. This encoding was done to eliminate the UnicodeEncodeError I was getting before doing so. I then used Beautiful soup to parse the page contents as html and return all the text content. To eliminate html code I didn't want in my text corpus, I created a dictionary of all the tags used on the page. After defining a string to keep my text content, I made a list of all the tags in the dictionary I didn't want to keep. Then I used a for loop to check the tags of each word. BeautifulSoup's .parent allows you access an element’s parent element - in this case our html tags. So tag not in my garbage list was kept and appended to my bigString string. I then used the replace method to get rid of slashes and new lines from my string. Finally to complete my input.txt, I wrote the contents of my string to the file. 

![ICP7_2_code1](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP7/images/ICP7_2_code1.PNG?raw=true "ICP7_2_code1")

After the creation of my input.txt file, I imported all my needed NLP methods from the nltk library. Next I opened my input.txt file as read-only and generated a string bigString from its contents. 

To complete the first objective of tokenization, I used both the sent_tokenize and word_tokenize methods on my string to create both a tokenized sentence and word list. 

![ICP7_2_code2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP7/images/ICP7_2_code2.PNG?raw=true "ICP7_2_code2")

Tokenization output samples:
 
Sentence token (stoken) sample output: 

![ICP7_2_output_stoken](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP7/images/ICP7_2_output_stoken.PNG?raw=true "ICP7_2_output_stoken")

***
Word token (wtoken) sample output: 

![ICP7_2_output_wtoken](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP7/images/ICP7_2_output_wtoken.PNG?raw=true "ICP7_2_output_wtoken")
***

Parts of speech is implemented in a single line using pos_tag on my word token list.
![ICP7_2_code3](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP7/images/ICP7_2_code3.PNG?raw=true "ICP7_2_code3")

Parts of speech sample output:

![ICP7_2_output_pos](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP7/images/ICP7_2_output_pos.PNG?raw=true "ICP7_2_output_pos")

Stemming is implemented by first defining our stemmers (Porter, Lancaster, and Snowball). Then I created three lists for the output of each concatenated with the word the stemming is being applied to. Using a for loop, each list is appended to with its respective stemmer. 

![ICP7_2_code4](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP7/images/ICP7_2_code4.PNG?raw=true "ICP7_2_code4")

Stemming sample output (stemList_P[5:10]):

![ICP7_2_output_stemming](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP7/images/ICP7_2_output_stemming.PNG?raw=true "ICP7_2_output_stemming")

Lemmatization is implemented in almost an identical manner that stemming is. First I created a list for the output the lemmatization concatenated with the word the lemmatization is being applied to. Using a for loop, the list is appended to.

![ICP7_2_code5](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP7/images/ICP7_2_code5.PNG?raw=true "ICP7_2_code5")

Lemmatization sample output:
![ICP7_2_output_lem](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP7/images/ICP7_2_output_lem.PNG?raw=true "ICP7_2_output_lem")

Trigrams are created by using the ngram method on my string and defining the split to 3.
![ICP7_2_code6](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP7/images/ICP7_2_code6.PNG?raw=true "ICP7_2_code6")

Trigram sample output:

![ICP7_2_output_trigrams](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP7/images/ICP7_2_output_trigrams.PNG?raw=true "ICP7_2_output_trigrams")
***

Finally, Named Entity Recognition is implemented by creating a list for the NER output. Next a for loop applies the combined ne_chunk, pos_tag, and wordpunct_tokenize methods on each sentence in my stokens list. The NER list is then appended with the applied NER output. 

![ICP7_2_code7](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP7/images/ICP7_2_code7.PNG?raw=true "ICP7_2_code7")

NER sample output:

![ICP7_2_output_ner](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP7/images/ICP7_2_output_ner.PNG?raw=true "ICP7_2_output_ner")

2d.[Video Link](https://youtu.be/7AFZwj1pypk)

2e. Executing this assignment really showed how to implement a lot of natural learning methods on a data set. Additionally I learning about the importance of doing preprocessing on data for NLP methods. There wasn't much challenge in implementing the methods but I wish I understood the use cases for the methods more. 
***







