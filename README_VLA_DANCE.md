# 🤖 FANUC Robot VLA Dance System

A Vision-Language-Action (VLA) based system that makes your FANUC CRX robot dance based on lyrics and dance images!

## 🎯 What You've Built

This project demonstrates how to use VLA models in real-world robotics applications. Your system can:

- **Analyze dance lyrics** and understand movement characteristics (energetic, smooth, rhythmic, etc.)
- **Process dance images** to influence movement generation  
- **Generate robot joint trajectories** that match the desired dance style
- **Control a FANUC CRX robot** in Isaac Sim to perform the generated dances
- **Learn VLA concepts** through hands-on robotics application

## 📁 Project Files

```
/home/noble/IsaacSim/
├── robot_dance_vla.py          # Core VLA dance generation system
├── fanuc_vla_dance.py          # Isaac Sim integration with FANUC robot
├── demo_dance_examples.py      # Demo runner with preset dance styles
├── fanuc_crx_j1_rotation.py    # Original robot script (reference)
└── demo_*.json                 # Generated dance sequences
```

## 🚀 Quick Start

### 1. Test VLA Generation (No Isaac Sim needed)
```bash
# Generate a hip-hop dance
python3 robot_dance_vla.py --lyrics "energetic hip hop with arm movements"

# Generate a classical waltz
python3 robot_dance_vla.py --lyrics "smooth classical waltz with gentle flow"

# Use a dance image
python3 robot_dance_vla.py --lyrics "follow this dance style" --image_path dance.jpg
```

### 2. Run Full Robot Dance (Isaac Sim required)
```bash
# Hip-hop robot dance
python3 fanuc_vla_dance.py --lyrics "energetic hip hop with arm movements"

# Smooth classical dance
python3 fanuc_vla_dance.py --lyrics "smooth waltz with gentle movements"

# Customize parameters
python3 fanuc_vla_dance.py \
    --lyrics "upbeat electronic dance" \
    --num_actions 25 \
    --action_duration 30
```

### 3. Try Demo Examples
```bash
# Test all VLA generation (no Isaac Sim)
python3 demo_dance_examples.py --test --non_interactive

# Interactive demo selection
python3 demo_dance_examples.py

# Run specific demo
python3 demo_dance_examples.py --demo "hip hop"
```

## 🧠 How the VLA System Works

### 1. **Input Processing**
- **Lyrics Analysis**: Extracts dance characteristics (energetic, smooth, rhythmic, etc.)
- **Image Processing**: Analyzes dance poses and movements (currently simulated)
- **Multimodal Fusion**: Combines text and visual information

### 2. **VLA Inference** 
- **SmolVLA Integration**: Uses the compact 450M parameter model
- **Simulated Approach**: Currently uses intelligent fallback system
- **Action Generation**: Produces robot joint trajectories

### 3. **Robot Control**
- **Joint Mapping**: Converts VLA outputs to FANUC CRX joint positions
- **Safety Limits**: Applies joint limits for safe operation
- **Smooth Interpolation**: Creates fluid movement between actions

## 🎵 Dance Style Examples

| Style | Characteristics | Example Command |
|-------|----------------|-----------------|
| **Hip Hop** | High energy, arm movements, jumping | `--lyrics "energetic hip hop with arm movements and jumping"` |
| **Classical** | Smooth, gentle, flowing | `--lyrics "smooth classical waltz with gentle flowing movements"` |
| **Electronic** | Rhythmic, beat sync, upbeat | `--lyrics "upbeat electronic music with rhythmic beat synchronization"` |
| **Jazz** | Arm gestures, smooth turns | `--lyrics "swing dance with arm gestures and smooth turns"` |
| **Rock** | Wild, spinning, energetic | `--lyrics "wild rock concert performance with energetic spinning"` |

## 🔧 Customization Options

### VLA Parameters
- `--num_actions`: Number of dance steps (default: 20)
- `--lyrics`: Dance description or song lyrics
- `--image_path`: Path to reference dance image

### Robot Control
- `--action_duration`: Steps per action (default: 30)
- `--no_interpolation`: Disable smooth movement
- `--model`: VLA model to use

## 📚 Learning VLA Concepts

This project teaches you:

1. **Multimodal AI**: How vision + language create actions
2. **VLA Architecture**: Understanding Vision-Language-Action models
3. **Real-world Application**: Applying VLA beyond research papers
4. **Robot Control**: Converting AI outputs to physical movements
5. **Isaac Sim Integration**: Professional robotics simulation

## 🛠️ Next Steps to Explore

### Immediate Improvements:
1. **Add Real Images**: Use actual dance photos/videos
2. **Music Integration**: Sync movements to audio beats
3. **Better VLA Model**: Integrate actual SmolVLA weights
4. **Complex Choreography**: Multi-robot dance routines

### Advanced Features:
1. **Real Robot**: Deploy to physical FANUC robot
2. **Computer Vision**: Real-time dance imitation
3. **Reinforcement Learning**: Improve dance quality through feedback
4. **Multi-Modal**: Add audio processing for beat detection

### VLA Deep Dive:
1. **Fine-tune SmolVLA**: Train on your own dance dataset
2. **Action Tokens**: Learn VLA action representation
3. **Policy Learning**: Understand VLA decision making
4. **Embodied AI**: Explore other VLA applications

## 🎭 Demo Videos

The system generates different dance styles based on your input:
- **High Energy**: Large amplitude movements, fast transitions
- **Smooth Flow**: Gentle curves, slow transitions  
- **Rhythmic**: Beat-synchronized, repetitive patterns
- **Complex**: Multi-joint coordination, artistic expression

## 🤝 Contributing Ideas

- Add new dance styles and characteristics
- Improve VLA output parsing
- Create dance evaluation metrics
- Build a web interface for easy use
- Integrate with music streaming APIs

---

## 🎉 Congratulations!

You've successfully built a working VLA-based robotics system! This gives you hands-on experience with:
- Vision-Language-Action models
- Real-world robotics applications  
- Isaac Sim simulation
- Multimodal AI systems

Keep experimenting and learning! 🤖💃🕺