# genderedwords
this repository is about my workflow to filter lyrics for gendered words 

to use GPUstack you have to have access to https://gpustack.unibe.ch/v1

to run the code gendered_words_with_reference_datasets.py
you have to create an .env file in your repository 
that contains the following:

GPUSTACK_BASE_URL=https://gpustack.unibe.ch/v1
GPUSTACK_API_KEY= "insert key here"
QWEN_MODEL=qwen3.8-27b

additionally you have to set the right paths to both .csv files to access them, in the code provided they are set to my local folder on my computer

