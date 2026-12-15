Privacy-Preserving Wi-Fi-Based Intelligent Fall Detection and Alert System 

Problem Statement

Falls among elderly people and individuals who may require additional safety monitoring can lead to serious consequences, particularly when they occur indoors without anyone nearby to notice or provide timely assistance. Existing fall-detection approaches commonly rely on cameras or wearable devices, which can introduce privacy concerns, require continuous device usage, or depend on regular charging and maintenance. There is a need to explore a contactless, privacy-preserving indoor monitoring approach that can identify potential fall events and notify caregivers without continuously recording video or requiring the person to wear a device.

Description

Wi-FiSense is a hardware-integrated, privacy-preserving indoor fall-detection prototype that explores the use of Wi-Fi signal variations to identify potential human fall events. The system uses a compatible Wi-Fi transmitter and sensing receiver to acquire wireless channel measurements, including Channel State Information (CSI) where supported by the selected hardware. These measurements are processed to identify movement-related patterns.

The project is organized into three interconnected submodules:

1. Wi-Fi Sensing Hardware: Establishes the wireless sensing setup, acquires channel measurements, and transfers the collected data to the processing system.
2. Signal Processing and AI/ML Detection: Performs signal preprocessing, feature extraction, and machine-learning-based activity classification to identify potential fall patterns.
3. Verification and Alert System: Applies two-stage temporal verification to reduce false alarms and generates an alert when a potential fall is sufficiently supported by the detection results.

The integrated system is designed to provide a physical alert interface and a monitoring dashboard for displaying detection status, confidence information, verification results, and event history.

The project is being developed as an initial proof-of-concept. Its performance will be evaluated through controlled data collection and testing. It is intended as a supplementary indoor safety-monitoring approach and not as a replacement for medical supervision or emergency services.

Key Features

- Contactless Wi-Fi Sensing: Explores human activity detection using wireless channel variations without requiring cameras or wearable sensors.
- Real-Time Signal Acquisition: Collects Wi-Fi channel measurements through compatible sensing hardware.
- AI/ML-Based Activity Detection: Processes signal features to distinguish normal activities from potential fall patterns.
- Two-Stage Temporal Verification: Evaluates a potential fall candidate and subsequent signal behaviour to help reduce false alarms.
- Confidence-Based Decision Support: Uses model confidence and verification results to support the final detection decision.
- Physical Alert Mechanism: Provides an alert interface using hardware indicators such as a buzzer and LED.
- Monitoring Dashboard and Event Logging: Displays system status, detection information, confidence values, timestamps, and recorded events.

Technologies Used

The following technologies form the planned prototype stack. Update this section to match the components actually selected and implemented.

- Programming Language: Python
- Data Processing: NumPy, Pandas
- Signal Processing: SciPy
- Machine Learning: Scikit-learn
- Dashboard / Backend: Flask or FastAPI (final framework to be confirmed)
- Data Storage: CSV or SQLite (final storage method to be confirmed)
- Wireless Sensing: Wi-Fi Channel State Information (CSI), subject to hardware and driver compatibility
- Hardware Integration: Compatible Wi-Fi transmitter and receiver, with a suitable controller and physical alert components.

Tools Used

- Visual Studio Code – Development environment.
- Git – Source code version control.
- GitHub – Repository hosting and team collaboration.
- Draw.io – System architecture and block diagram design.
- Python development and testing tools – Code execution, debugging, and model evaluation.

Team Members

Name| Roll Number| Role
Madhumithra | [Roll Number]| Team Lead, Wi-Fi Sensing Hardware
Gayathri devi V|7376252AL124| Wi-Fi Hardware Integration and Data Acquisition
Pradakshina A B H|7376252AL181| Signal Processing and Feature Extraction
DUL HIFUL L |7376252AL123| Machine Learning and Fall Detection
MOHAMED IRFAN R 
| 7376252AD242| Temporal Verification and Alert Hardware
Amshini S |7376252AL109| Dashboard, Event Logging and System Integration

How to Run

To be added.

Setup instructions, hardware configuration, dependency installation, dataset preparation, model execution, and dashboard startup commands will be documented after the hardware and software implementation is finalized.
