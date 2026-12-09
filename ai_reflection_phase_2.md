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
The Human-only pair focused on the implementing t-SNE on feature maps of the 4 encoder and 4 decoder levels of the models.The strategy that was followed was to divide the image in 9 tiles and investigating the activations of the 8 selected layers by implementing t-SNE on each feature map's data and visualize them in 3 different perceptions/colorings:

a) based on mean activation of the feature map,

b)based on the tile ID, 

c)based on the channel ID 

### AI-aid pair
The AI-pair focused on the investigation of the evolution of the denoising and segmentation process from layer to layer extracting and analysing feature maps of the 4 encoder levels and the 4 decoder levels of the model. Particularly, the analysis of denoising process included consideration of the images as points of an initial space, extracting the features and implementing PCA on each investigated layer and presenting how effectively the degraded and processed (partial denoised) images are separated on the particular PCA space. Addtionally, the analysis of the segmentation process included consideraton of pixels of an image as points of an initial space, extracting the features and implementing PCA on each investigated layer and presenting how effectively the object pixels are separated from the background pixels.
The further process included the activation maps visualization on the selected layers, so as to derive the parts of the image that each endoder/decoder stage focuses on.

-The PCA method of the AI-pair tries to depict how the segmention process is improved for lavel/layer to layer without investigating the feuatures of the initial image are responsible for that separation improvement. This is better clarified with activation maps.

-The t-SNE method of the Human-only pair tries how strongly the t-SNE grouping result is correlated with the region of the image(tile ID), intensity of activations and channels ID 



## 2. Visualizations' reflection 

### Human-only pair
The visualizations of the Human-only pair were focused the presenting 3 different perceptions of the t-SNE method for the 8 selected layers of the model.
The visulizations were very informative about how t-SNE grouping is correlated with the region of the image , the level of mean of activations of each map and channels ID

### AI-aid pair
The AI-aid pair uses the LLM contribution to create enhanced data analysis/statistics for the PCA implemtation outputs' interpretation.
Additioanlly, the AI-aid created activation maps visualization makes the regions of the image that are activated in each endoder/decoder stage obvious to the human.
-So, with AI usage it is made more clear on the model investigators what features of the intial image are correlated with segmentation process from stage to stage.

## 3. Investigation Findings 

### Human-only pair
-Both paths(upsampling and downsampling ) follow the same depth trend: channels decide at high resolution, tiles at low resolution.

-The content of them is different. The shallow encoder groups are image copies, edge filters and speckle or texture channels. The high resolution decoder groups are cell outlines, gradient-like maps and filled cells on a flat background.

-The decoder activations are larger, up to about ±2000 compared to about −900 to +500 in the encoder.

The border effect shows up in both paths: a top-edge band in many maps and strong edge responses in the deepest block (res_down_3 channels 2, 6 and 19, res_up_3 channel 159).

### AI-aid pair
Based on the activation maps the fuction of the selected leyer can be summarised as below:

Encoder 1-Capture low-level visual information as:
Basic intensity variations,local fluorescence patterns,initial cellular shapes, basic edges and contours, general spatial distribution of cells.

Encoder 2-Focus on cellular morphology and structural features like:
Cellular morphology,cell shape and size, local structural organization, cell boundaries and contours, differences in fluorescence intensity between cells.

Encoder 3-Emphasize on intracellular patterns and discriminative cellular features like:
Localized intracellular fluorescence patterns, more complex cellular morphology, spatial relationships between cellular structures, cell-specific intensity distributions, discriminative morphological characteristics.

Encoder 4-Emphasize on high-level cellular features like:
Complex cellular representations, characteristic cellular patterns, higher-level morphological information, discriminative features for distinguishing cellular regions from the background, combinations of lower-level structural features.

Decoder 1- Emphasize on high-level semantic and cellular information like:
General localization of cellular regions, Identification of cell-associated structures, High-level cellular representations, spatial organization of cells.
contextual information distinguishing cellular regions from the background.

Decoder 2-Focus on cellular structure refinement based on characteristics like:
Cell shape and morphology, individual cellular regions, relative cell size, structural organization of neighboring cells, refinement of cellular contours.

Decoder 3-Focus on fine-grained cellular structures and boundaries like:
Cell contours and boundaries, separation between adjacent cells, local cellular structures, fine morphological characteristics, localized fluorescence patterns.

Decoder 4- Emphasize on pixel-level localization and segmentation refinement to recover information like:
Precise cell boundaries, individual cell outlines, fine spatial details, separation of touching cells, accurate localization of cellular regions.
pixel-level information required for segmentation

Regarding PCA method analysis can be shown that noise and blur makes the images to separate from clean ones and that only the matching restoration model(denoising the image) makes them to 'enter' the cluster of clean images. 


-The two pairs follow different directions to inspect different mechanisms of the model. The methods followed by each pair focused on  different findings because of different methos implemented  and so it was unavaidable not appear findings that other side did not overlook.Particularly, the human-only pair found that the deep layers group  image by region and that shallow layers group them by channel. This is something that was overlooked by the AI-aid pair as the analysis followed was averaged over tiles. On the other hand, the AI-aid pair made a study of all type degraded images, in contrast with human-only pair that didn't made such one.

-During LLM usage, it was proposed (even it had complete knowledge of the  model ) to proceed in Grad-CAM implemention. After debugging process, CHATGPT conclude that Grad-CAM was unable to be implemented in the particuler model and proposed to replace Grad-CAM with activation maps. This was an event of misinterpratation of the information given to the LLM that misleaded the explanation process.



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



