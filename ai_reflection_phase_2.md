# Reflection on GenAI Usage – Phase II
**AI-aided pair:**

| First name | Last name | Student ID |
|------------|-----------|------------|
| Paul      | Lehner   | 12145051   |
| Ioannis      | Laskos     | 12440903   |

**Group name:** Cell Investigators  
**Model:** Cellpose3 (denoise_cyto3, cyto3)  
**Dataset:** cyto2 (train_cyto2)  
**GenAI tool used:** CHATGPT  
**Detailed record:** see `ai-interactions/`
---

## 1. Investigating Direction

### Human-only pair

### AI-aid pair
The AI-pair focused on the investigation of the evolution of the denoising and segmentation process from layer to layer extracting and analysing feature maps of the 4 encoder levels and the 4 decoder levels of the model. Particularly, the analysis of denoising process included consideration of the images as points of an initial space, extracting the features and implementing PCA on each investigated layer and presenting how effectively the degraded and processed (partial denoised) images are separated on the particular PCA space. Addtionally, the analysis of the segmentation process included consideraton of pixels of an image as points of an initial space, extracting the features and implementing PCA on each investigated layer and presenting how effectively the object pixels are separated from the background pixels.
The further process included the activation maps visualization on the selected layers, so as to derive the parts of the image that each endoder/decoder stage focuses on.


## 2. Visualizations' reflection 

### Human-only pair

### AI-aid pair


## 3. Investigation Findings 

### Human-only pair

### AI-aid pair


## 4. Collaboration with AI
#### The interaction with the AI technology for explanation of the Cellpose model followed a stepwise approach using LLMs as collaborator.
Step 1:Investigate basic architechture analysis of the model - Ask LLM for giving fundanamnetal information for understanding the Model Architecture

Step 2:Investigate which layers/stages to be analysed for each model part  - Ask LLM for giving proposal about the layers to be investigated

Step 3:Request methods proposal for explain the model parts- - Ask LLM for giving proposal about the methods to be used to explain the model based on thge model structure

Step 4:Request verification of the selected methods and visualization of the results.
Step 5:Redirect the methods of explanation (used visual methods) when the initially selected methods could not technically implemented-Ask the LLM for alterantive methods' proposals when the initially proposed methods failed 

-The most helpful part of the AI use was in visualization stage of the analysed data, as complex features of the model from particualr layers can be effectively presented

-The less helpful part was the initial information givenby the LLM  about the model structure as the structure can be perceived by the manual exploration of the model by the human

-The intervention of the human was crucial  in the validation of the processed data and the validation of the proposed by the LLM layers to be investiogated 
as any faulty proposal of the LLM on those stages can lead to faulty conclusion of the model's investigation

-The process of an effective collaboration of human with AI should follow a closed loop form. Human initiative, ask LLM's further process and analysis, assessment of the LLMs results by human when is possible.  



