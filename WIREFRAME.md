# Medical Dashboard - Wireframe

## Layout Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                    MEDICAL IMAGING DASHBOARD                     │
│                    (X-Ray Disease Detection)                     │
└─────────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────────┐
│                                                                   │
│  ┌─────────────────────────┐  ┌──────────────────────────────┐  │
│  │   IMAGE UPLOAD AREA     │  │   RESULT DISPLAY AREA        │  │
│  │   (Drag & Drop)         │  │   (Segmentation + Heatmap)   │  │
│  │                         │  │                              │  │
│  │   📁 Drag here or       │  │                              │  │
│  │      Click to Upload    │  │   [Loading spinner / Result] │  │
│  │                         │  │                              │  │
│  │   Accepted: JPEG, PNG   │  │   Confidence: ___%           │  │
│  │   Max size: 10MB        │  │                              │  │
│  │                         │  │                              │  │
│  └─────────────────────────┘  └──────────────────────────────┘  │
│                                                                   │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │              ANALYSIS DETAILS / METADATA                 │   │
│  │  ├─ Model: U-Net v1.0                                   │   │
│  │  ├─ Processing Time: 2.3s                               │   │
│  │  ├─ Disease: [Detected / Not Detected]                  │   │
│  │  ├─ Severity: [Low / Medium / High]                     │   │
│  │  └─ Download Results [CSV] [Image]                      │   │
│  └──────────────────────────────────────────────────────────┘   │
│                                                                   │
└──────────────────────────────────────────────────────────────────┘
```

## Component Breakdown

### 1. Header Section
- Title: "Medical Imaging Dashboard"
- Subtitle: "AI-Powered X-Ray Analysis"
- User info (optional): Doctor/Technician name
- Logo (Medical icon)

### 2. Left Panel - Upload Area (40% width)
- **Drag & Drop Zone**: Main interactive area
  - Shows upload icon when empty
  - Shows preview thumbnail when file selected
  - File input (hidden, triggered by click)
  
- **File Info**: Below upload area
  - Supported formats: JPEG, PNG
  - Maximum file size: 10MB
  - Last uploaded: [timestamp]

- **Upload Button**: Secondary click-to-upload option
- **Clear Button**: To reset and upload new image

### 3. Right Panel - Result Display (60% width)
- **Image Container**: Original image + segmentation overlay
  - Original X-ray on background
  - Heatmap overlay with disease regions highlighted
  - Zoom controls (optional)
  - Toggle: "Original" / "Heatmap" / "Overlay" buttons

- **Confidence Score**: Prominent display
  - Percentage bar (0-100%)
  - Color-coded: Red (Low) → Yellow (Medium) → Green (High)
  - Exact percentage text

- **Quick Actions**:
  - Download segmentation image
  - Download report (PDF/CSV)
  - Share analysis (optional)

### 4. Status Area (Bottom)
- Loading indicator with progress
- Error messages (red alert)
- Success message (green)
- Processing time

### 5. Metadata Panel (Expandable)
- Model version used
- Processing duration
- Disease classification
- Severity assessment
- Timestamp of analysis

## UX Considerations

✓ **For Doctors/Nurses**:
- Intuitive drag-and-drop (no tech background needed)
- Clear visual feedback (loading, errors, success)
- Large, readable text
- High contrast for readability
- Quick export of results for records

✓ **Responsive Design**:
- Desktop: Two-column layout (primary)
- Tablet: Stacked layout with tabs
- Mobile: Full-width upload, results below

✓ **Accessibility**:
- WCAG 2.1 AA compliant
- Keyboard navigation
- Screen reader support
- Color-blind friendly (not just colors for status)

## Color Scheme
- **Primary**: Medical blue (#0066CC)
- **Success**: Green (#00AA00)
- **Warning**: Yellow (#FFCC00)
- **Error**: Red (#CC0000)
- **Background**: Light gray (#F5F5F5)
- **Text**: Dark gray (#333333)
