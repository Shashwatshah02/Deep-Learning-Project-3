"""Build the five-page paper from the archived study and team metadata."""
import json
from xml.sax.saxutils import escape

import pandas as pd
from PIL import Image
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics as fonts
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

for file, alias in [('lmr10','Roman'), ('lmbx10','Bold'), ('lmri10','Italic')]:
    face = fonts.EmbeddedType1Face(f'fonts/{file}.afm', f'fonts/{file}.pfb')
    face.ascent, face.descent = float(face.ascent), float(face.descent)
    fonts.registerTypeFace(face)
    fonts.registerFont(fonts.Font(alias, face.name, 'WinAnsiEncoding'))
fonts.registerFontFamily('Roman', normal='Roman', bold='Bold', italic='Italic')
team = json.load(open('team.json'))
c = Canvas('ShortcutLearning.pdf', pagesize=(612,792))
c.setAuthor(team['authors'])


def center(text, size, font='Roman'):
    global y
    y -= size + 4
    assert fonts.stringWidth(text, font, size) <= 520
    c.setFont(font, size)
    c.drawCentredString(306, y, text)


def page(i, title):
    global y, section, sub
    if i > 1:
        c.showPage()
    y = 750
    section, sub = i, 0
    c.setFont('Roman', 10)
    c.drawCentredString(306, 28, str(i))
    if i == 1:
        c.setTitle(title)
        center(title, 17)
        center(team['authors'], 12)
        center('NYU Tandon, CS-GY 6953 Deep Learning (Fall 2026), Project 3', 10)
        url = team['repository']
        center('Code and results   ' + url, 10)
        c.linkURL(url, (85,y-2,527,y+10))
        y -= 10
        title = 'Overview'
    y -= 18
    c.setFont('Bold', 13)
    c.drawString(46, y, f'{i}   {title}')
    y -= 8


def p(s, n=10.8):
    global y
    style = ParagraphStyle('body', fontName='Roman', fontSize=n, leading=n*1.26, alignment=4)
    paragraph = Paragraph(s, style)
    y -= paragraph.wrap(520,760)[1]
    paragraph.drawOn(c,46,y)
    y -= 7


def h(s):
    global y, sub
    sub += 1
    y -= 18
    c.setFont('Bold',11)
    c.drawString(46,y,f'{section}.{sub}   {s}')
    y -= 6


def fig(name,w=520):
    global y
    path = 'results/'+name+'.png'
    a,b = Image.open(path).size
    y -= b*w/a
    c.drawImage(path,(612-w)/2,y,w,b*w/a)
    y -= 6


def grid(rows,widths):
    global y
    c.line(46,y,566,y)
    for i,row in enumerate(rows):
        y -= 20
        x = 46
        c.setFont('Roman' if i else 'Bold',10)
        for item,w in zip(row,widths):
            c.drawString(x+5,y+6,item)
            x += w
        if i == 0 or i == len(rows)-1:
            c.line(46,y,566,y)
    y -= 8


def end():
    print('Page',section,'bottom margin',round(y))
    assert y > 39


df=pd.read_csv('results/runs.csv').query('size==4 and p==100')
def val(d,a,m,k='conflict',sd=True):
    z=df.query('dataset==@d and arch==@a and method==@m')[k]
    return f'{z.mean():.2f}'+(f' ± {z.std():.2f}' if sd else '')
methods=['always','clean','fixed','fade','reverse']
names=['Always','Never','Fixed','Fade out','Fade in']
page(1,'When does a color patch become a shortcut?')
h('Research question')
p('If a classifier sees the same total number of predictive color patches, does it matter <i>when</i> it sees them? We compare gradual removal with gradual introduction and constant exposure. At test time we hold the underlying image fixed and replace the patch with one that indicates a different class.')
fig('conditions',400)
p('Four interventions on digit 7. The random color is an illustrative draw. Parentheses identify the class encoded by the patch.',9.5)
h('Main finding')
p('On MNIST, a small convolutional network classified <b>99.68%</b> of digits correctly when the color matched the label. With a conflicting patch, accuracy fell to <b>19.68%</b>. We expected gradual removal to encourage recognition of digit shapes. Instead, introducing patches gradually achieved 79.20% conflict accuracy, compared with 56.66% for gradual removal and 64.54% for constant half exposure.')
p('The advantage depended on the task and architecture. On Fashion-MNIST the same introduction schedule scored 39.59%, below the 44.69% removal mean. A fully connected network also showed little separation between schedules on MNIST. The evidence supports testing exposure order alongside total exposure, with no single schedule winning across settings.')
h('Motivation and prior work')
p('Geirhos et al. [1] describe how decision rules can succeed on familiar tests yet fail under changed conditions. Colored MNIST in Arjovsky et al. [2] provides a controlled setting for studying spurious color. We keep ten classes, preserve the original image area and place the cue in a separate margin. This lets us change color without erasing strokes.')
p('Yang et al. [3] study the emergence of spurious features early in training and use importance sampling to mitigate bias. We instead vary patch visibility over time. Our experiment compares opposite schedules at equal exposure and then repeats the comparison with an identical final epoch.')
h('Predictions')
p('<b>H1</b> Stronger color-label agreement will reduce conflict accuracy. <b>H2</b> Increasing patch size will amplify the effect. <b>H3</b> Gradual removal will outperform constant half exposure because the last updates must rely on image content.')
end()
page(2,'Isolating the effect of exposure order')
h('Images and labels')
p('For each dataset [4, 5], a fixed permutation (seed 2026) selects 8,000 training and 1,000 disjoint validation images from the official training split. We reserve all 10,000 official test images. We divide pixel values by 255, average each 2 × 2 block to produce a 14 × 14 image, repeat it across RGB channels and add four black columns on the right.')
p('A square at the top right takes one of ten colors equally spaced in HSV hue at full saturation and value. Its class index is the hue index. At agreement p, exactly p percent of training images get their own class color. Each remaining image gets a uniformly sampled alternative. Color assignments persist across epochs. A hidden patch leaves the margin black.')
h('Networks and training')
p('The baseline CNN uses two padded 3 × 3 convolutions (8 then 16 channels), each followed by ReLU and 2 × 2 max pooling, then a 64-unit ReLU layer and ten logits. We also test a two-block residual CNN with 12 channels and a multilayer perceptron (MLP) with hidden widths 128 and 64. Architectures differ in capacity, so we compare schedules within each one.')
p('All runs use cross-entropy, Adam at 0.002, batches of 200, seven epochs and the final weights after 280 updates. Seeds 11, 22 and 33 pair initialization, data order and patch selection rankings across schedules within each architecture. The split is common across seeds. We report means and sample standard deviations, not confidence intervals.')
h('Controlled comparisons')
p('<b>Agreement.</b> With a 4 × 4 patch always present, vary p over 10, 25, 50, 75, 90 and 100%. <b>Size.</b> At 100% agreement, vary the side from 1 to 4 pixels. Both sweeps use the MNIST CNN.')
p('<b>Timing.</b> At full agreement and side four, Fixed shows 4,000 patches each epoch. Fade out starts at 8,000 and decreases linearly to zero, rounding to the nearest image. Fade in reverses this sequence. Each shows exactly 28,000 patches in 56,000 presentations. Always and Never bound exposure. We repeat these five policies on both additional MNIST models and the Fashion-MNIST CNN.')
h('Evaluation protocol')
p('Aligned uses the true color. Absent leaves the margin black. Random samples all ten colors. Conflict samples only the nine incorrect colors, uniformly for each image with a fixed seed (71, before the random draw). We use conflict accuracy as the primary endpoint. Validation tracks absent and cyclic wrong colors (label plus one modulo ten). No checkpoint selection uses test results. The final-epoch control on page 4 is exploratory.')
h('What the comparison controls')
p('The 96 runs cover 32 configurations with three seeds each. Within a seed, each pair of schedules uses the same minibatches and the same ranking of images for patch visibility in each epoch. Selecting different numbers from those rankings changes which images receive a patch. The comparison therefore matches exposure across the dataset as a whole. Individual images can receive different numbers of patches.')
h('Implementation checks')
p('We archived per-image predictions for all 96 CPU runs. The analysis recomputes accuracy from the prediction arrays, checks wrong-color assignments and verifies patch counts. These checks establish consistency between saved predictions and tables. It does not estimate uncertainty across different training subsets.')
end()
page(3,'Reliability and size change the error rate')
fig('sweeps',450)
p('<b>Figure 1.</b> MNIST CNN accuracy under four test conditions. Points show three-seed means and bars show one sample standard deviation. The two sweeps share the same 4 × 4, 100% endpoint.',9.5)
h('A small change near perfect agreement matters')
p('At 10% agreement, aligned and conflict accuracy differed by only 0.12 percentage points. Raising agreement from 75% to 90% reduced conflict accuracy from 89.15% to 78.24%. The final ten percentage points of agreement produced a much larger decline to 19.68%. At perfect agreement the model never encountered an example contradicting the patch during training.')
p('At 90% agreement, removing the patch entirely was more damaging than supplying a wrong one (66.23% versus 78.24%). A blank margin was itself unfamiliar. The monotonic decline across all six agreement levels supports H1. This is why accuracy with a missing cue cannot substitute for testing contradictory cues.')
h('Larger patches increase vulnerability')
p('A one-pixel cue produced 94.28% conflict accuracy. At sides two, three and four the means were 64.52%, 32.93% and 19.68%. This supports H2 within the tested range. Increasing area also changes total signal energy and interaction with pooling, so this experiment cannot isolate which mechanism drove the effect.')
h('Removing a patch and resisting it are different skills')
grid([['MNIST CNN','Aligned','Absent','Random','Conflict ± SD','Cue followed']]+[[l]+[val('mnist','cnn',m,k,k=='conflict') for k in ['aligned','absent','random','conflict','follow']] for l,m in zip(names,methods)],[105,71,71,70,105,98])
p('<b>Table 1.</b> Percentages. The last column counts predictions equal to the wrong patch label. Never achieves 94.18% on blank margins but only 62.42% under conflict. A novel colored margin can disrupt a network even without a learned color-label mapping.',9.5)
end()
page(4,'The timing effect depends on the task')
grid([['Policy','MNIST CNN','Residual CNN','MNIST MLP','Fashion CNN']]+[[l]+[val(d,a,m) for d,a in [('mnist','cnn'),('mnist','res'),('mnist','mlp'),('fashion','cnn')]] for l,m in zip(names,methods)],[83,108,112,108,109])
p('<b>Table 2.</b> Conflict accuracy (% ± sample SD). The residual CNN uses MNIST. Only the bottom three policies match total patch exposure.',9.5)
h('The proposed removal schedule did not consistently help')
p('On the MNIST CNN, Fade out trailed Fixed for all three seeds. Fade in beat Fade out by 27.57, 14.27 and 25.78 points. The residual CNN showed a larger gap, with 81.84% for Fade in and 49.23% for Fade out. An early period of clean images may help convolutional models learn shape before a reliable cue appears. We did not measure internal representations, so this remains a hypothesis.')
p('On Fashion-MNIST, Fade out exceeded Fixed by 1.77 points on average, less than the variation across seeds. The MLP had less than one point separating the matched schedules. These results qualify H3. If irrelevant colors can be randomized throughout training, the 10% agreement run on page 3 even surpassed every matched schedule on MNIST.')
fig('curves',427)
p('<b>Figure 2.</b> Exposure and mean cyclic validation accuracy. The cyclic rule only tests one alternative color per class. Its high final scores for the three matched schedules conceal their separation under broader conflicts. A single wrong-color mapping is a weak robustness check.',9.5)
h('Follow-up with the final epoch held constant')
p('After inspecting the first results we added 12 CNN runs. Visibility fell from 100% to 0% in 20-point steps over six epochs or rose in reverse. Both finished at 50% with identical final patch masks. MNIST scored 57.52 ± 2.29% for early exposure and 78.10 ± 7.05% for late exposure. On Fashion-MNIST the means were 44.03% and 43.24%. The MNIST difference persisted even with identical last-epoch inputs. Accuracy without patches also converged to 93.14% and 93.53%, respectively, despite a 20.58-point gap under conflict.')
end()
page(5,'How the shortcut fails')
fig('errors',385)
p('<b>Figure 3.</b> MNIST, seed 11. The Always CNN classified each unmarked digit correctly, then chose the wrong cue with over 95% softmax confidence. The first four qualifying examples corrected by Fade in appear above the first four it missed. These selected examples illustrate failure modes, not their frequency.',9.5)
p('Across seeds, adding a conflicting patch changed 77.66% of Always predictions. On 15.78% of all test images the prediction moved from the correct unmarked digit to the specific wrong cue. For Fade in those rates fell to 20.49% and 4.25%. The bottom row shows why improved average accuracy still leaves individual failures.')
h('Limits and next steps')
p('We used a fixed subset, three seeds, short training and a synthetic cue with known location. Adjacent hues share RGB components. The test samples one wrong hue per image, and the validation and test splits differ. Evaluating all nine alternatives on each example would separate hue effects from sample variation. Matching per-image exposure counts would also sharpen the aggregate schedule comparison.')
p('<b>Conclusion.</b> When misleading patches are possible, test both absent and contradictory cues. On MNIST the strongest protection in the agreement sweep came from showing varied, uninformative colors. If total informative exposure is fixed, its timing can also materially affect the outcome.')
h('Contributions and reproducibility')
p(escape(team['contributions'])+' OpenAI ChatGPT/Codex assisted with study design, implementation, experiment execution, analysis and manuscript preparation. The repository provides all 96 runs, predictions and reproduction commands. Experiments ran on CPU.',9.5)
h('References')
p('[1] Geirhos et al. Shortcut learning in deep neural networks. Nature Machine Intelligence 2, 665-673 (2020).<br/>[2] Arjovsky et al. Invariant Risk Minimization. arXiv:1907.02893 (2019).<br/>[3] Yang et al. Identifying Spurious Biases Early in Training through the Lens of Simplicity Bias. <link href="https://proceedings.mlr.press/v238/yang24c.html">AISTATS 238, 2953-2961 (2024).</link><br/>[4] LeCun et al. Gradient-based learning applied to document recognition. Proceedings of the IEEE (1998).<br/>[5] Xiao, Rasul and Vollgraf. Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms. arXiv:1708.07747 (2017).',9)
end()
c.save()
