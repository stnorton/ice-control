# Project Requirements Document: Spatio-Temporal Evaluation of Dangerous Takeaways

## 1. Project Overview
**Objective:** Build an end-to-end data pipeline and interactive application that evaluates teams and defensive players based on their "Net Threat Generated via Takeaways." The project will transition takeaway events from binary counting stats into continuous spatial metrics by evaluating where possession is won, how dangerous that possession becomes, the resulting change in expected threat using Markov state logic, and whether the takeaway sequence leads to a high-xG shot.

**Deliverables:**
1. A scalable PySpark ETL pipeline that flattens nested tracking data and engineers time-windowed spatial features.
2. An Expected Threat (xT) model calculating the pre- and post-takeaway probability surfaces, with xT swing as the primary evaluation metric.
3. Integration with an existing xG model from `../hockey_proj` to identify takeaway sequences that lead to high-xG shots.
4. An interactive Streamlit dashboard allowing users to visualize individual takeaway events, aggregate player and team takeaway danger generation, and identify the areas of the ice where teams create and concede the most dangerous takeaways.

---

## 2. Technical Stack & Architecture
*   **Compute & ETL:** Databricks Free Edition (Serverless Compute), PySpark (Spark Connect API).
*   **Local IDE:** Visual Studio Code (via Databricks Extension).
*   **Modeling & Frontend:** Python, scikit-learn, Streamlit.
*   **Data Source:** Stathletes Big Data Cup Open Data (Event, Tracking, and Shifts CSVs).

---

## 3. Data Pipeline & Logic Requirements

### Phase 1: Ingestion & Filtering
*   **Constraint Management:** Due to Databricks Free Edition limits (no outbound internet access, serverless timeouts), data must not be scraped directly from GitHub via a notebook.
*   **Action:** Download the raw CSVs locally. Use the full available Big Data Cup 2026 dataset unless future compute constraints require targeted filtering for debugging or smoke tests.
*   **Storage:** Upload the filtered CSVs directly into the Databricks Workspace storage or Unity Catalog volumes.

### Phase 2: Time-Window Joins (PySpark)
*   **Event Isolation:** Filter event data for `Takeaway` events. Use the event taxonomy defined in the Big Data Cup 2026 data documentation, including downstream event types such as `Play`, `Incomplete Play`, `Shot`, `Goal`, `Puck Recovery`, `Dump In/Out`, `Zone Entry`, `Faceoff Win`, and `Penalty Taken` as needed to track the takeaway sequence until the play is dead.
*   **Look-Ahead Windowing:** Use PySpark window functions and sequence logic partitioned by `game_id` and `period` to follow the takeaway possession chain until the play is dead, including stoppages caused by a turnover, shot, whistle, puck out of play, or other terminal event.
*   **Coordinate Joining:** Join the 10-skater tracking data to the event timeline to capture the X and Y coordinates at T-minus 1.0 seconds (Pre-Takeaway), T-plus 1.5 seconds (Post-Takeaway / Early Possession Outcome), and the coordinates of any downstream shot tied to the takeaway sequence.

### Phase 3: Threat Delta Calculation
The pipeline must calculate the net threat swing created by the takeaway, while also flagging sequences that generate dangerous shots:
*   **Scenario A (Takeaway Team Establishes Possession):** The takeaway directly creates controlled possession for the defending team.
    Net Value = xT (Takeaway Team Post-Takeaway) + xT (Opponent Pre-Takeaway)
*   **Scenario B (Loose Puck / Opponent Recovery):** The takeaway disrupts possession, but the opponent retains or quickly regains control.
    Net Value = xT (Opponent Pre-Takeaway) - xT (Opponent Post-Recovery)
*   **Dangerous Shot Flagging:** For takeaway sequences that lead to a shot before the play ends, score the shot with the existing xG model and flag high-xG outcomes above a configurable threshold.
*   **Spatial Output:** Produce hexbin-based spatial summaries showing where teams and players generate the highest xT takeaways, and where teams give up the highest xT and xG takeaway sequences.
*   **Output:** Aggregated Delta tables grouped by `player_name` and `team_name`, plus spatial-area summary tables, containing pre/post coordinates, possession state, the calculated threat delta, and downstream xG indicators.

### Phase 4: Local Export & Deployment
*   Query the finalized PySpark Delta table and export the aggregated results locally.
*   Build the Streamlit application offline to bypass the Free Edition's lack of application hosting and batch inference support.

---

## 4. VS Code & Databricks Integration Setup Guide

The Databricks Extension for VS Code allows you to write PySpark locally while executing the DataFrame operations on Databricks Serverless compute in the cloud. This provides full IDE functionality (IntelliSense, Git version control) without exhausting local memory.

### Step 1: Install the Extension
1. Open VS Code and navigate to the Extensions view.
2. Search for **Databricks** (published by Databricks) and click **Install**.
3. A Databricks logo will appear in your left sidebar. 

### Step 2: Initialize the Project
1. Click the Databricks sidebar icon and select **Create a new project**.
2. When prompted for a directory, select your local repository folder.
3. Choose the **Host** (your Databricks Free Edition workspace URL).
4. The extension will prompt you to authenticate via your browser. (Free Edition utilizes standard OAuth U2M browser login).

### Step 3: Configure Serverless Compute
Databricks Free Edition relies exclusively on Serverless compute. You must configure the extension to target this environment.
1. In the Databricks extension panel, locate the **Configuration** view.
2. Next to **Cluster**, click the gear icon (Configure cluster).
3. In the VS Code Command Palette that drops down, select **Serverless**. 

### Step 4: Setup Python & Databricks Connect v2
Databricks Connect bridges your local code to the serverless cluster. 
1. In the Configuration view, locate the **Python Environment** section.
2. Click the red **Activate Virtual Environment** item.
3. Select **Venv** in the Command Palette.
4. The extension will automatically create a local virtual environment and install `databricks-connect`. 

### Crucial Free Edition Development Constraints
When writing your PySpark code in VS Code, you must adhere to the following serverless limitations:
*   **Spark Connect Only:** Serverless utilizes the Spark Connect API. You must use PySpark DataFrame APIs. Legacy Spark RDD APIs are entirely unsupported and will fail.
*   **Local Data Limits:** If you test code by creating DataFrames from local arrays using `spark.createDataFrame`, the total row size cannot exceed 128MB.
*   **State Persistence:** Metadata is cached in serverless sessions, but if the serverless compute scales down due to inactivity, your session context (like temporary views) will reset. Write intermediate steps to Delta tables rather than relying on global temp views.
