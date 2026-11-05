Use the architecture for data validation inside the docs/adr folder to create data cleaning process. 
Note that it must flow from config to component to step to pipeline. 
Data cleaning comes after data validation and must not repeat any step under data validation or data ingestion. 
It must also use zenml artifact management instead of relying on I/O operation from stored local artifacts. 
This instructions can be found in the data ingestion architecture decision record. 
Just customize it to data cleaning and remember that the pipeline flow is data ingesion, data validation, data cleaning, etc.
