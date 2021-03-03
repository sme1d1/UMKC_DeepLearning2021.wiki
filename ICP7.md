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

Output: Accuracy improved with the change in classifier and ngram range, but went down with the addition of the stop words argument. It is curious as to why our accuracy dropped .12% but it is such a negligible decrease, I think the performance increase from eliminating the stop words is preferential. 

***
1d. [Video Link](https://youtu.be/VMG3T9MLDEE)

1e. This problem taught me the benefits of preprocessing or data to enhance the performance of our text classification model. There wasn't any challenge except that some of the language in the question was ambiguous; the assignment says to use the right modules from NLTK and then asks us to us SVM. NLTK has an SVM module that is depreciated so that confused me at first - apart from the misstart, everything else went smoothly.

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







