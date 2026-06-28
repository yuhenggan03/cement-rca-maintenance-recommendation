\# Intelligent RCA and Maintenance Recommendation System for Cement Production



This repository contains the source code for an intelligent Root Cause Analysis (RCA) and maintenance recommendation system developed for cement production maintenance support. The system combines a rule-based RCA engine with a Sentence-BERT (SBERT)-based recommendation module to analyse SCADA Alarm \& Event logs and retrieve relevant historical maintenance actions.



The project was developed as a Final Year Project to support maintenance troubleshooting by improving the way alarm incidents are analysed, classified, and linked with previous maintenance records.



\---



\## Project Overview



Industrial SCADA systems can generate large numbers of alarm and event records during abnormal operating conditions. These alarms may be repetitive, noisy, and difficult to interpret manually. As a result, maintenance engineers may require additional time to identify the actual root cause and determine the most suitable corrective action.



This project addresses the problem by developing a local web-based decision support system that can:



\* Group related SCADA alarms into structured incidents

\* Extract fault-related incident features

\* Classify probable root-cause categories using rule-based reasoning

\* Retrieve similar historical maintenance cases using SBERT-based semantic similarity

\* Present RCA results and recommendations through a Streamlit interface

\* Allow engineer feedback to update the maintenance casebase



\---



\## Main Features



\* SCADA Alarm \& Event log preprocessing

\* Historical maintenance report preprocessing

\* Alarm incident grouping and feature extraction

\* Rule-based RCA classification

\* Severity level and RCA confidence scoring

\* Evidence summary and recommended maintenance checks

\* SBERT-based maintenance case recommendation

\* TF-IDF fallback when SBERT is unavailable

\* Context-based recommendation re-ranking

\* Streamlit-based local web user interface

\* Engineer feedback and validated casebase update



\---



\## System Architecture



The system consists of five main modules:



| Module                     | Description                                                                       |

| -------------------------- | --------------------------------------------------------------------------------- |

| Data Import Module         | Imports SCADA Alarm \& Event logs and maintenance report data into SQLite          |

| Incident Processing Module | Groups alarm records into incidents and extracts fault-related features           |

| Rule-Based RCA Module      | Classifies incidents into probable root-cause categories                          |

| Recommendation Module      | Retrieves similar historical maintenance cases using SBERT and context re-ranking |

| Streamlit UI Module        | Displays dashboard, RCA results, recommendations, and historical cases            |



\---



\## Project Structure



```text

cement-rca-maintenance-recommendation/

│

├── app.py

├── create\_database.py

├── import\_scada.py

├── import\_maintenance.py

├── rca\_group\_and\_extract.py

├── rca\_inference\_engine.py

├── build\_maintenance\_casebase.py

├── recommend\_from\_maintenance.py

├── recommendation\_db\_utils.py

├── rca\_to\_recommendation.py

│

├── database/

│   └── cement\_rca.db

│

├── README.md

├── requirements.txt

└── .gitignore

```



\---



\## Main Source Files



| File                            | Purpose                                                     |

| ------------------------------- | ----------------------------------------------------------- |

| `app.py`                        | Streamlit local web interface                               |

| `create\_database.py`            | Creates the SQLite database and main tables                 |

| `import\_scada.py`               | Imports and normalizes SCADA Alarm \& Event logs             |

| `import\_maintenance.py`         | Imports and normalizes historical maintenance reports       |

| `rca\_group\_and\_extract.py`      | Groups alarms into incidents and extracts incident features |

| `rca\_inference\_engine.py`       | Performs rule-based RCA classification                      |

| `build\_maintenance\_casebase.py` | Builds the structured maintenance casebase                  |

| `recommend\_from\_maintenance.py` | Performs SBERT/TF-IDF-based maintenance recommendation      |

| `recommendation\_db\_utils.py`    | Saves recommendation results, feedback, and validated cases |

| `rca\_to\_recommendation.py`      | Connects RCA output with the recommendation module          |



\---



\## Technologies Used



\* Python

\* SQLite

\* Streamlit

\* Pandas

\* NumPy

\* Scikit-learn

\* Sentence-BERT

\* Altair

\* OpenPyXL



\---



\## Step-by-Step Guideline



\### Step 1: Clone or Download the Project



Clone the repository using Git:



```bash

git clone https://github.com/yuhenggan03/cement-rca-maintenance-recommendation.git

```



Then move into the project folder:



```bash

cd cement-rca-maintenance-recommendation

```



Alternatively, the project can be downloaded as a ZIP file from GitHub and extracted manually.



\---



\### Step 2: Install Python



Make sure Python is installed on the computer. This project is developed using Python and requires the packages listed in `requirements.txt`.



To check whether Python is installed, run:



```bash

python --version

```



\---



\### Step 3: Install Required Packages



Install all required Python libraries by running:



```bash

pip install -r requirements.txt

```



The required packages include Streamlit, Pandas, NumPy, Scikit-learn, Sentence-BERT, Altair, and OpenPyXL.



\---



\### Step 4: Check the Database File



The system uses an SQLite database located at:



```text

database/cement\_rca.db

```



Make sure the database folder and database file exist before running the Streamlit application.



The expected structure is:



```text

database/

└── cement\_rca.db

```



\---



\### Step 5: Run the Streamlit Application



Start the system by running:



```bash

streamlit run app.py

```



After running this command, the system will open in a local web browser. The default local address is usually:



```text

http://localhost:8501

```



\---



\### Step 6: Use the Dashboard Page



In the Streamlit sidebar, select:



```text

Dashboard Scada Alarm

```



This page displays:



\* Total grouped SCADA incidents

\* High severity incident count

\* Most frequent RCA category

\* Most affected equipment

\* Weekly and monthly alarm trends

\* Severity distribution

\* Root-cause category summary

\* Recent SCADA incident records



\---



\### Step 7: Use the New Case Analysis Page



In the sidebar, select:



```text

New Case Analysis

```



This page provides two modes:



1\. \*\*Use existing SCADA RCA incident\*\*



&#x20;  \* Select an existing incident ID.

&#x20;  \* View the generated RCA summary.

&#x20;  \* Generate related maintenance recommendations.



2\. \*\*Manual problem input\*\*



&#x20;  \* Enter a new problem description manually.

&#x20;  \* Optionally enter alarm evidence such as duration, alarm count, and event type.

&#x20;  \* Generate RCA and maintenance recommendation results.



The system will display:



\* Root-cause category

\* Severity level

\* RCA confidence

\* Evidence summary

\* Recommended checks

\* Similar historical maintenance cases



\---



\### Step 8: Save Engineer Feedback



After reviewing the recommendation, the engineer can:



\* Select a recommended historical case

\* Accept or reject the recommendation

\* Enter the actual maintenance action taken

\* Add engineer comments

\* Save the feedback as a new validated case



If saved as a validated case, the new record will be added into the maintenance casebase for future recommendation.



\---



\### Step 9: View Case History



In the sidebar, select:



```text

Case History

```



This page displays:



\* Historical SCADA incident records

\* RCA results

\* Recommendation query text

\* Validated maintenance casebase records



Users can also search by case ID, equipment number, problem description, or action taken.



\---



\## Optional: Rebuild the Database



If the database needs to be rebuilt from raw data, run the following scripts in order:



```bash

python create\_database.py

python import\_scada.py

python import\_maintenance.py

python rca\_group\_and\_extract.py

python rca\_inference\_engine.py

python build\_maintenance\_casebase.py

streamlit run app.py

```



If the included SQLite database is already available, this step is not required. The system can be launched directly using:



```bash

streamlit run app.py

```



\---



\## RCA Output



The rule-based RCA engine generates the following outputs:



\* Probable root cause

\* Root-cause category

\* Severity level

\* RCA confidence score

\* Evidence summary

\* Recommended checks

\* Recommendation query text



Example root-cause categories include:



\* Electrical protection trip

\* Local stop condition

\* Not ready interlock

\* Return feedback fault

\* Mode selection issue

\* Communication feedback issue

\* Power supply or breaker issue

\* Temperature or overheating condition

\* Multi-alarm sequence

\* Unknown or insufficient alarm pattern



\---



\## Recommendation Output



The maintenance recommendation module retrieves relevant historical maintenance cases based on:



\* Problem similarity

\* Case similarity

\* Equipment match

\* Area match

\* Maintenance category match

\* Keyword overlap

\* Action style overlap

\* Context-based ranking score



The system uses SBERT for semantic similarity and falls back to TF-IDF if SBERT is not available.



\---



\## Streamlit Interface



The local web interface includes three main pages:



1\. \*\*Dashboard SCADA Alarm\*\*

&#x20;  Displays grouped incident trends, severity distribution, root-cause categories, and affected equipment.



2\. \*\*New Case Analysis\*\*

&#x20;  Allows users to select existing SCADA RCA incidents or manually enter a problem description to generate RCA and maintenance recommendations.



3\. \*\*Case History\*\*

&#x20;  Displays historical SCADA RCA records and validated maintenance casebase records.



\---



\## Troubleshooting



\### Problem: Streamlit command not found



Install Streamlit again:



```bash

pip install streamlit

```



\### Problem: Database not found



Make sure the database file exists at:



```text

database/cement\_rca.db

```



\### Problem: Required package not found



Install all dependencies again:



```bash

pip install -r requirements.txt

```



\### Problem: SBERT model loading takes time



The first run may take longer because the Sentence-BERT model needs to be loaded. If SBERT is unavailable, the system can still use TF-IDF similarity as a fallback.



\---



\## Author



Gan Yu Heng

