import streamlit as st
import json
import os
from typing import Dict, List, Any, Optional, Tuple
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from sklearn.metrics import precision_score, recall_score, f1_score
from openai import OpenAI

# the newest OpenAI model is "gpt-5" which was released August 7, 2025.
# do not change this unless explicitly requested by the user
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")

# ============================================================================
# MOCK DATA GENERATION
# ============================================================================

def generate_mock_data():
    """Generate mock ground truth and LLM outputs for testing"""
    
    # Ground truth data - invoice extraction example
    ground_truth = {
        "invoice_number": "INV-2024-001",
        "invoice_date": "2024-03-15",
        "vendor_name": "Acme Corporation",
        "vendor_address": "123 Main St, New York, NY 10001",
        "total_amount": "1250.00",
        "currency": "USD",
        "line_items": [
            {"description": "Software License", "quantity": "1", "unit_price": "1000.00", "total": "1000.00"},
            {"description": "Support Services", "quantity": "5", "unit_price": "50.00", "total": "250.00"}
        ],
        "payment_terms": "Net 30",
        "customer_name": "Tech Solutions Inc"
    }
    
    # Model 1 output - Good accuracy
    model1_output = {
        "invoice_number": "INV-2024-001",
        "invoice_date": "2024-03-15",
        "vendor_name": "Acme Corporation",
        "vendor_address": "123 Main St, New York, NY 10001",
        "total_amount": "1250.00",
        "currency": "USD",
        "line_items": [
            {"description": "Software License", "quantity": "1", "unit_price": "1000.00", "total": "1000.00"},
            {"description": "Support Services", "quantity": "5", "unit_price": "50.00", "total": "250.00"}
        ],
        "payment_terms": "Net 30",
        "customer_name": "Tech Solutions Inc"
    }
    
    # Model 2 output - Moderate accuracy with some errors
    model2_output = {
        "invoice_number": "INV-2024-001",
        "invoice_date": "03/15/2024",  # Different format
        "vendor_name": "ACME Corp",  # Slightly different
        "vendor_address": "123 Main Street, NY 10001",  # Missing city
        "total_amount": "1250",  # Missing decimals
        "currency": "USD",
        "line_items": [
            {"description": "Software License", "quantity": "1", "unit_price": "1000", "total": "1000"},
            {"description": "Support", "quantity": "5", "unit_price": "50", "total": "250"}
        ],
        "payment_terms": "30 days",  # Different format
        "customer_name": "Tech Solutions Inc"
    }
    
    # Model 3 output - Lower accuracy with missing fields
    model3_output = {
        "invoice_number": "INV-2024-001",
        "invoice_date": "2024-03-15",
        "vendor_name": "Acme Corporation",
        "total_amount": "1250.00",
        "currency": "USD",
        "line_items": [
            {"description": "Software License", "total": "1000.00"},
            {"description": "Support Services", "total": "250.00"}
        ],
        "customer_name": "Tech Solutions"  # Incomplete
    }
    
    return ground_truth, [
        {"model_name": "GPT-4", "output": model1_output},
        {"model_name": "Claude-3", "output": model2_output},
        {"model_name": "Gemini-Pro", "output": model3_output}
    ]

# ============================================================================
# EVALUATION METRICS
# ============================================================================

def normalize_value(value: Any) -> str:
    """Normalize values for comparison"""
    if value is None:
        return ""
    if isinstance(value, (list, dict)):
        return json.dumps(value, sort_keys=True)
    return str(value).strip().lower()

def calculate_field_level_metrics(ground_truth: Dict, model_output: Dict) -> Dict[str, Any]:
    """Calculate precision, recall, F1, and exact match at field level"""
    
    # Flatten nested structures for comparison
    def flatten_dict(d: Dict, parent_key: str = '', sep: str = '.') -> Dict:
        items = []
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            if isinstance(v, dict):
                items.extend(flatten_dict(v, new_key, sep=sep).items())
            elif isinstance(v, list) and v and isinstance(v[0], dict):
                for i, item in enumerate(v):
                    items.extend(flatten_dict(item, f"{new_key}[{i}]", sep=sep).items())
            else:
                items.append((new_key, v))
        return dict(items)
    
    gt_flat = flatten_dict(ground_truth)
    mo_flat = flatten_dict(model_output)
    
    # Get all unique fields
    all_fields = set(gt_flat.keys()) | set(mo_flat.keys())
    
    # Calculate metrics
    true_positives = 0
    false_positives = 0
    false_negatives = 0
    exact_matches = 0
    total_fields = len(all_fields)
    
    field_details = []
    
    for field in all_fields:
        gt_value = normalize_value(gt_flat.get(field))
        mo_value = normalize_value(mo_flat.get(field))
        
        is_match = gt_value == mo_value
        
        if field in gt_flat and field in mo_flat:
            if is_match:
                true_positives += 1
                exact_matches += 1
                status = "✓ Exact Match"
            else:
                false_positives += 1
                false_negatives += 1
                status = "✗ Mismatch"
        elif field in gt_flat:
            false_negatives += 1
            status = "✗ Missing"
        else:
            false_positives += 1
            status = "✗ Extra Field"
        
        field_details.append({
            "field": field,
            "ground_truth": gt_flat.get(field, "N/A"),
            "model_output": mo_flat.get(field, "N/A"),
            "status": status
        })
    
    # Calculate metrics
    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    exact_match_ratio = exact_matches / total_fields if total_fields > 0 else 0
    
    return {
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "exact_match_ratio": exact_match_ratio,
        "exact_matches": exact_matches,
        "total_fields": total_fields,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "field_details": field_details
    }

def calculate_composite_score(metrics: Dict[str, float]) -> float:
    """Calculate composite score from multiple metrics"""
    # Weighted average: F1 (50%), Exact Match (30%), Precision (10%), Recall (10%)
    score = (
        metrics["f1_score"] * 0.5 +
        metrics["exact_match_ratio"] * 0.3 +
        metrics["precision"] * 0.1 +
        metrics["recall"] * 0.1
    ) * 100
    return round(score, 2)

# ============================================================================
# LLM-AS-JUDGE EVALUATION
# ============================================================================

def llm_as_judge_evaluate(model_outputs: List[Dict]) -> List[Dict[str, Any]]:
    """Use LLM to judge and score model outputs when ground truth is not available"""
    
    if not OPENAI_API_KEY:
        st.error("OpenAI API key is required for LLM-as-judge evaluation. Please provide OPENAI_API_KEY in secrets.")
        return []
    
    client = OpenAI(api_key=OPENAI_API_KEY)
    
    results = []
    
    for model_data in model_outputs:
        model_name = model_data["model_name"]
        output = model_data["output"]
        
        try:
            # Prepare prompt for LLM judge
            prompt = f"""You are an expert evaluator for data extraction systems. Evaluate the following extracted data based on these criteria:

1. Completeness: Are all important fields present?
2. Consistency: Are the field values formatted consistently?
3. Structure: Is the data well-structured and organized?
4. Quality: Do the values appear accurate and well-extracted?

Extracted Data:
{json.dumps(output, indent=2)}

Provide scores (0-100) for each criterion and an overall score. Also provide a brief explanation.

Respond in JSON format:
{{
    "completeness_score": <0-100>,
    "consistency_score": <0-100>,
    "structure_score": <0-100>,
    "quality_score": <0-100>,
    "overall_score": <0-100>,
    "explanation": "<brief explanation>",
    "strengths": ["strength1", "strength2"],
    "weaknesses": ["weakness1", "weakness2"]
}}"""

            response = client.chat.completions.create(
                model="gpt-5",
                messages=[
                    {"role": "system", "content": "You are a data extraction evaluation expert. Provide objective, detailed assessments."},
                    {"role": "user", "content": prompt}
                ],
                response_format={"type": "json_object"},
                max_completion_tokens=2048
            )
            
            evaluation = json.loads(response.choices[0].message.content or "{}")
            
            results.append({
                "model_name": model_name,
                "overall_score": evaluation.get("overall_score", 0),
                "completeness_score": evaluation.get("completeness_score", 0),
                "consistency_score": evaluation.get("consistency_score", 0),
                "structure_score": evaluation.get("structure_score", 0),
                "quality_score": evaluation.get("quality_score", 0),
                "explanation": evaluation.get("explanation", ""),
                "strengths": evaluation.get("strengths", []),
                "weaknesses": evaluation.get("weaknesses", [])
            })
            
        except Exception as e:
            st.error(f"Error evaluating {model_name}: {str(e)}")
            results.append({
                "model_name": model_name,
                "overall_score": 0,
                "error": str(e)
            })
    
    return results

# ============================================================================
# VISUALIZATION
# ============================================================================

def create_metrics_chart(evaluation_results: List[Dict]) -> go.Figure:
    """Create a radar chart comparing model metrics"""
    
    models = [r["model_name"] for r in evaluation_results]
    
    # Prepare data for radar chart
    metrics = ["Precision", "Recall", "F1 Score", "Exact Match"]
    
    fig = go.Figure()
    
    for result in evaluation_results:
        values = [
            result["metrics"]["precision"] * 100,
            result["metrics"]["recall"] * 100,
            result["metrics"]["f1_score"] * 100,
            result["metrics"]["exact_match_ratio"] * 100
        ]
        
        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=metrics,
            fill='toself',
            name=result["model_name"]
        ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 100]
            )
        ),
        showlegend=True,
        title="Model Performance Comparison"
    )
    
    return fig

def create_score_comparison_chart(evaluation_results: List[Dict]) -> go.Figure:
    """Create bar chart of composite scores"""
    
    models = [r["model_name"] for r in evaluation_results]
    scores = [r["composite_score"] for r in evaluation_results]
    
    fig = go.Figure(data=[
        go.Bar(
            x=models,
            y=scores,
            text=[f"{s:.2f}" for s in scores],
            textposition='auto',
            marker_color=['gold' if s == max(scores) else 'lightblue' for s in scores]
        )
    ])
    
    fig.update_layout(
        title="Composite Scores by Model",
        xaxis_title="Model",
        yaxis_title="Composite Score",
        yaxis=dict(range=[0, 100])
    )
    
    return fig

def create_llm_judge_chart(llm_results: List[Dict]) -> Optional[go.Figure]:
    """Create comparison chart for LLM-as-judge results"""
    
    models = [r["model_name"] for r in llm_results if "error" not in r]
    
    if not models:
        return None
    
    metrics = ["Completeness", "Consistency", "Structure", "Quality", "Overall"]
    
    fig = go.Figure()
    
    for result in llm_results:
        if "error" in result:
            continue
            
        values = [
            result.get("completeness_score", 0),
            result.get("consistency_score", 0),
            result.get("structure_score", 0),
            result.get("quality_score", 0),
            result.get("overall_score", 0)
        ]
        
        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=metrics,
            fill='toself',
            name=result["model_name"]
        ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 100]
            )
        ),
        showlegend=True,
        title="LLM-as-Judge Evaluation Results"
    )
    
    return fig

# ============================================================================
# STREAMLIT UI
# ============================================================================

def main():
    st.set_page_config(page_title="LLM Extraction Evaluator", layout="wide")
    
    st.title("🎯 LLM Extraction Evaluator")
    st.markdown("Compare and evaluate LLM extraction results with ground truth or using LLM-as-judge")
    
    # Sidebar
    with st.sidebar:
        st.header("Configuration")
        
        evaluation_mode = st.radio(
            "Evaluation Mode",
            ["Ground Truth Comparison", "LLM-as-Judge", "Use Mock Data"],
            help="Choose whether to compare against ground truth or use LLM to judge outputs"
        )
        
        st.markdown("---")
        st.markdown("### About")
        st.markdown("""
        This app evaluates LLM extraction results using:
        - **Precision**: Accuracy of extracted fields
        - **Recall**: Coverage of all fields
        - **F1 Score**: Harmonic mean of precision and recall
        - **Exact Match**: Percentage of perfectly matched fields
        - **Composite Score**: Weighted combination of all metrics
        """)
    
    # Main content
    if evaluation_mode == "Use Mock Data":
        st.info("Using generated mock data for demonstration")
        
        ground_truth, model_outputs = generate_mock_data()
        
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Ground Truth Data")
            st.json(ground_truth)
        
        with col2:
            st.subheader("Model Outputs")
            for model_data in model_outputs:
                with st.expander(f"📊 {model_data['model_name']}"):
                    st.json(model_data["output"])
        
        if st.button("Evaluate Models", type="primary"):
            with st.spinner("Evaluating models..."):
                # Evaluate each model
                evaluation_results = []
                
                for model_data in model_outputs:
                    metrics = calculate_field_level_metrics(ground_truth, model_data["output"])
                    composite_score = calculate_composite_score(metrics)
                    
                    evaluation_results.append({
                        "model_name": model_data["model_name"],
                        "metrics": metrics,
                        "composite_score": composite_score
                    })
                
                # Sort by composite score
                evaluation_results.sort(key=lambda x: x["composite_score"], reverse=True)
                
                # Display best model
                best_model = evaluation_results[0]
                st.success(f"🏆 Best Model: **{best_model['model_name']}** (Score: {best_model['composite_score']:.2f}/100)")
                
                # Display metrics
                st.subheader("📊 Evaluation Results")
                
                # Create tabs for different views
                tab1, tab2, tab3 = st.tabs(["Summary", "Detailed Metrics", "Field-Level Analysis"])
                
                with tab1:
                    # Summary table
                    summary_data = []
                    for result in evaluation_results:
                        summary_data.append({
                            "Model": result["model_name"],
                            "Composite Score": f"{result['composite_score']:.2f}",
                            "F1 Score": f"{result['metrics']['f1_score']*100:.2f}%",
                            "Precision": f"{result['metrics']['precision']*100:.2f}%",
                            "Recall": f"{result['metrics']['recall']*100:.2f}%",
                            "Exact Match": f"{result['metrics']['exact_match_ratio']*100:.2f}%"
                        })
                    
                    st.dataframe(summary_data, use_container_width=True)
                    
                    # Visualizations
                    col1, col2 = st.columns(2)
                    with col1:
                        st.plotly_chart(create_score_comparison_chart(evaluation_results), use_container_width=True)
                    with col2:
                        st.plotly_chart(create_metrics_chart(evaluation_results), use_container_width=True)
                
                with tab2:
                    for result in evaluation_results:
                        with st.expander(f"📈 {result['model_name']} - Detailed Metrics"):
                            col1, col2, col3, col4 = st.columns(4)
                            with col1:
                                st.metric("Precision", f"{result['metrics']['precision']*100:.2f}%")
                            with col2:
                                st.metric("Recall", f"{result['metrics']['recall']*100:.2f}%")
                            with col3:
                                st.metric("F1 Score", f"{result['metrics']['f1_score']*100:.2f}%")
                            with col4:
                                st.metric("Exact Match", f"{result['metrics']['exact_match_ratio']*100:.2f}%")
                            
                            st.markdown("---")
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.metric("True Positives", result['metrics']['true_positives'])
                            with col2:
                                st.metric("False Positives", result['metrics']['false_positives'])
                            with col3:
                                st.metric("False Negatives", result['metrics']['false_negatives'])
                
                with tab3:
                    for result in evaluation_results:
                        with st.expander(f"🔍 {result['model_name']} - Field-Level Analysis"):
                            field_df = pd.DataFrame(result['metrics']['field_details'])
                            st.dataframe(field_df, use_container_width=True)
    
    elif evaluation_mode == "Ground Truth Comparison":
        st.subheader("Upload Files")
        
        col1, col2 = st.columns(2)
        
        with col1:
            ground_truth_file = st.file_uploader(
                "Upload Ground Truth (JSON)",
                type=['json'],
                help="Upload a JSON file containing the ground truth data"
            )
        
        with col2:
            model_files = st.file_uploader(
                "Upload Model Outputs (JSON)",
                type=['json'],
                accept_multiple_files=True,
                help="Upload one or more JSON files containing model outputs"
            )
        
        if ground_truth_file and model_files:
            try:
                # Load ground truth
                ground_truth = json.load(ground_truth_file)
                
                st.success(f"✓ Loaded ground truth with {len(ground_truth)} fields")
                
                # Load model outputs
                model_outputs = []
                for model_file in model_files:
                    model_output = json.load(model_file)
                    model_name = model_file.name.replace('.json', '')
                    model_outputs.append({
                        "model_name": model_name,
                        "output": model_output
                    })
                
                st.success(f"✓ Loaded {len(model_outputs)} model outputs")
                
                # Display data
                with st.expander("View Ground Truth"):
                    st.json(ground_truth)
                
                with st.expander("View Model Outputs"):
                    for model_data in model_outputs:
                        st.subheader(model_data["model_name"])
                        st.json(model_data["output"])
                
                if st.button("Evaluate Models", type="primary"):
                    with st.spinner("Evaluating models..."):
                        # Evaluate each model
                        evaluation_results = []
                        
                        for model_data in model_outputs:
                            metrics = calculate_field_level_metrics(ground_truth, model_data["output"])
                            composite_score = calculate_composite_score(metrics)
                            
                            evaluation_results.append({
                                "model_name": model_data["model_name"],
                                "metrics": metrics,
                                "composite_score": composite_score
                            })
                        
                        # Sort by composite score
                        evaluation_results.sort(key=lambda x: x["composite_score"], reverse=True)
                        
                        # Display best model
                        best_model = evaluation_results[0]
                        st.success(f"🏆 Best Model: **{best_model['model_name']}** (Score: {best_model['composite_score']:.2f}/100)")
                        
                        # Display results (same as mock data section)
                        st.subheader("📊 Evaluation Results")
                        
                        tab1, tab2, tab3 = st.tabs(["Summary", "Detailed Metrics", "Field-Level Analysis"])
                        
                        with tab1:
                            summary_data = []
                            for result in evaluation_results:
                                summary_data.append({
                                    "Model": result["model_name"],
                                    "Composite Score": f"{result['composite_score']:.2f}",
                                    "F1 Score": f"{result['metrics']['f1_score']*100:.2f}%",
                                    "Precision": f"{result['metrics']['precision']*100:.2f}%",
                                    "Recall": f"{result['metrics']['recall']*100:.2f}%",
                                    "Exact Match": f"{result['metrics']['exact_match_ratio']*100:.2f}%"
                                })
                            
                            st.dataframe(summary_data, use_container_width=True)
                            
                            col1, col2 = st.columns(2)
                            with col1:
                                st.plotly_chart(create_score_comparison_chart(evaluation_results), use_container_width=True)
                            with col2:
                                st.plotly_chart(create_metrics_chart(evaluation_results), use_container_width=True)
                        
                        with tab2:
                            for result in evaluation_results:
                                with st.expander(f"📈 {result['model_name']} - Detailed Metrics"):
                                    col1, col2, col3, col4 = st.columns(4)
                                    with col1:
                                        st.metric("Precision", f"{result['metrics']['precision']*100:.2f}%")
                                    with col2:
                                        st.metric("Recall", f"{result['metrics']['recall']*100:.2f}%")
                                    with col3:
                                        st.metric("F1 Score", f"{result['metrics']['f1_score']*100:.2f}%")
                                    with col4:
                                        st.metric("Exact Match", f"{result['metrics']['exact_match_ratio']*100:.2f}%")
                                    
                                    st.markdown("---")
                                    col1, col2, col3 = st.columns(3)
                                    with col1:
                                        st.metric("True Positives", result['metrics']['true_positives'])
                                    with col2:
                                        st.metric("False Positives", result['metrics']['false_positives'])
                                    with col3:
                                        st.metric("False Negatives", result['metrics']['false_negatives'])
                        
                        with tab3:
                            for result in evaluation_results:
                                with st.expander(f"🔍 {result['model_name']} - Field-Level Analysis"):
                                    field_df = pd.DataFrame(result['metrics']['field_details'])
                                    st.dataframe(field_df, use_container_width=True)
                
            except json.JSONDecodeError as e:
                st.error(f"Error parsing JSON: {str(e)}")
            except Exception as e:
                st.error(f"Error: {str(e)}")
    
    else:  # LLM-as-Judge mode
        st.subheader("Upload Model Outputs for LLM-as-Judge Evaluation")
        
        if not OPENAI_API_KEY:
            st.warning("⚠️ OpenAI API key is required for LLM-as-judge evaluation.")
            st.info("Please add OPENAI_API_KEY to your environment secrets.")
        
        model_files = st.file_uploader(
            "Upload Model Outputs (JSON)",
            type=['json'],
            accept_multiple_files=True,
            help="Upload one or more JSON files containing model outputs to be evaluated by LLM"
        )
        
        model_outputs = []
        if model_files:
            try:
                # Load model outputs
                for model_file in model_files:
                    model_output = json.load(model_file)
                    model_name = model_file.name.replace('.json', '')
                    model_outputs.append({
                        "model_name": model_name,
                        "output": model_output
                    })
                
                st.success(f"✓ Loaded {len(model_outputs)} model outputs")
                
                with st.expander("View Model Outputs"):
                    for model_data in model_outputs:
                        st.subheader(model_data["model_name"])
                        st.json(model_data["output"])
                
            except json.JSONDecodeError as e:
                st.error(f"Error parsing JSON: {str(e)}")
            except Exception as e:
                st.error(f"Error: {str(e)}")
        
        if st.button("Evaluate with LLM Judge", type="primary", disabled=not model_outputs or not OPENAI_API_KEY):
            with st.spinner("Evaluating with LLM judge..."):
                llm_results = llm_as_judge_evaluate(model_outputs)
                
                if llm_results:
                    # Sort by overall score
                    llm_results.sort(key=lambda x: x.get("overall_score", 0), reverse=True)
                    
                    # Display best model
                    best_model = llm_results[0]
                    if "error" not in best_model:
                        st.success(f"🏆 Best Model: **{best_model['model_name']}** (Score: {best_model['overall_score']:.2f}/100)")
                    
                    # Display results
                    st.subheader("📊 LLM Judge Evaluation Results")
                    
                    tab1, tab2 = st.tabs(["Summary", "Detailed Analysis"])
                    
                    with tab1:
                        summary_data = []
                        for result in llm_results:
                            if "error" not in result:
                                summary_data.append({
                                    "Model": result["model_name"],
                                    "Overall Score": f"{result['overall_score']:.2f}",
                                    "Completeness": f"{result['completeness_score']:.2f}",
                                    "Consistency": f"{result['consistency_score']:.2f}",
                                    "Structure": f"{result['structure_score']:.2f}",
                                    "Quality": f"{result['quality_score']:.2f}"
                                })
                        
                        if summary_data:
                            st.dataframe(summary_data, use_container_width=True)
                            
                            # Visualization
                            chart = create_llm_judge_chart(llm_results)
                            if chart:
                                st.plotly_chart(chart, use_container_width=True)
                    
                    with tab2:
                        for result in llm_results:
                            if "error" in result:
                                st.error(f"{result['model_name']}: {result['error']}")
                            else:
                                with st.expander(f"📈 {result['model_name']} - Detailed Analysis"):
                                    col1, col2, col3, col4, col5 = st.columns(5)
                                    with col1:
                                        st.metric("Overall", f"{result['overall_score']:.1f}")
                                    with col2:
                                        st.metric("Completeness", f"{result['completeness_score']:.1f}")
                                    with col3:
                                        st.metric("Consistency", f"{result['consistency_score']:.1f}")
                                    with col4:
                                        st.metric("Structure", f"{result['structure_score']:.1f}")
                                    with col5:
                                        st.metric("Quality", f"{result['quality_score']:.1f}")
                                    
                                    st.markdown("### Explanation")
                                    st.write(result.get("explanation", "No explanation provided"))
                                    
                                    col1, col2 = st.columns(2)
                                    with col1:
                                        st.markdown("### ✅ Strengths")
                                        for strength in result.get("strengths", []):
                                            st.write(f"- {strength}")
                                    
                                    with col2:
                                        st.markdown("### ⚠️ Weaknesses")
                                        for weakness in result.get("weaknesses", []):
                                            st.write(f"- {weakness}")
    
    # Download section for mock data
    if evaluation_mode == "Use Mock Data":
        st.markdown("---")
        st.subheader("📥 Download Mock Data")
        st.markdown("Download the mock data files to use as templates for your own evaluations")
        
        ground_truth, model_outputs = generate_mock_data()
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.download_button(
                label="Download Ground Truth",
                data=json.dumps(ground_truth, indent=2),
                file_name="ground_truth.json",
                mime="application/json"
            )
        
        with col2:
            st.download_button(
                label="Download GPT-4 Output",
                data=json.dumps(model_outputs[0]["output"], indent=2),
                file_name="gpt4_output.json",
                mime="application/json"
            )
        
        with col3:
            st.download_button(
                label="Download Claude-3 Output",
                data=json.dumps(model_outputs[1]["output"], indent=2),
                file_name="claude3_output.json",
                mime="application/json"
            )
        
        with col4:
            st.download_button(
                label="Download Gemini-Pro Output",
                data=json.dumps(model_outputs[2]["output"], indent=2),
                file_name="gemini_output.json",
                mime="application/json"
            )

if __name__ == "__main__":
    main()
