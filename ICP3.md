Scott McElfresh

# Python_Lesson3: Object-Oriented Python

a. ICP 3 was about the utilization of classes, web-scraping via the requests library with Beautiful-Soup, and Numpy. 

b. Our objective was to create three programs. 

1b. The first program objective was to write a program that created a class 'Employee' and a class 'Fulltime Employee' that inherited the properties of 'Employee'. A data member was created to count the total number of instances of 'Employee'. Constructors that initialized name, family, salary, and department created for the Employee class. Additionally, a function to average the salary of all Employees was created. Instances were to be created for both classes and have their member functions called. 

1c. Implementation
![ICP3_1a](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP3/images/ICP3_1_code1.PNG?raw=true "ICP3_1a")
![ICP3_1b](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP3/images/ICP3_1_code2.PNG?raw=true "ICP3_b1")

Output: the program prints out both instances' constructor values and the average salary of employees. 
***
![ICP3_1](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP3/images/ICP3_1.PNG?raw=true "ICP3_1")

***
1d.

1e. This was an insightful introduction to classes and parameterized constructors. I learned how to define classes and create objects. Additionally, I understand how class variables function and how to call member functions. I didn't find this program that challenging once I understood how to define classes and constructors. 
***
2b. The objective of the second program was to create a web scrapping program that extracted all the links from the Deep Learning wiki page and outputted them to a file. Additionally, the program would print the page's title.

2c. Implementation:
![ICP3_2a](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP3/images/ICP3_2_code1.PNG?raw=true "ICP3_2a")
Output: The program prints the page's title: print(soup.title.string) and outputs the links to [webscrape.txt](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP3/source/webscrape.txt)
***
![ICP3_2](https://github.com/sme1d1/UMKC_DeepLearning2021/blob/master/ICP/ICP3/images/ICP3_2.PNG?raw=true "ICP3_2")
***

2d.
2e. After looking further into the possibilities of web-scrapping, I feel like our program just scratches the surface of the use of the requests library and Beautiful Soup. Even so, I learned how to use the 'request.get' method to pull data from websites and how to parse that data with Beautiful Soup. The biggest challenge I faced in this assignment, was in formatting the extracted links. Wiki pages use a lot of internal links and citations as well as a top page anchor; all of these are collected using Soup's find_all('a') method. I included some logic in the program to format the links so they were all functional outside of the website and excluded the top anchor from the outputted file. 
2i. 
2ii.

3c. 

3d.
3e. 
3i. 
3ii.

c.Design/ implementation(include screenshots with explanations)
d.Video link 
e.Conclusion 
i.What you have learned from the ICP
ii.What the challenges you have faced

#### Video link:
https://youtu.be/-dIo0OQpJLs





