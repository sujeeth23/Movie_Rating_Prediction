import numpy as np
import pickle
import streamlit as st
import os
import pandas as pd
import altair as alt

xgb_model = pickle.load(open("movie_rating_model.pkl", "rb"))
sentence_model = pickle.load(open("sentence_model.pkl", "rb"))
genres_columns = pickle.load(open("genre_columns.pkl", "rb"))
avg_actor_rating = pickle.load(open("avg_actor_rating.pkl", "rb"))
avg_director_rating = pickle.load(open("avg_director_rating.pkl", "rb"))

st.set_page_config(page_title="Movie Rating Predictor", layout="wide")

st.markdown(
    """
    <div style="text-align:center; padding: 20px; background: linear-gradient(to right, #6DD5FA, #2980B9); border-radius:12px; color:white;">
        <h1 style="margin-bottom:0;">Movie Rating Predictor</h1>
        <p style="font-size:16px; margin-top:5px;">Enter movie details below to predict the rating</p>
    </div>
    """,
    unsafe_allow_html=True
)
st.markdown("<br>", unsafe_allow_html=True)

with st.container():
    st.markdown("Enter Movie Details")
    
    col1, col2 = st.columns(2)

    with col1:
        actors = st.text_input("Actors", placeholder="Enter actor names separated by commas")
    with col2:
        directors = st.text_input("Director", placeholder="Enter director names separated by commas")

    genres = st.text_input("Genres", placeholder="e.g., Action, Comedy")
    synopsis = st.text_area("Movie Synopsis", height=150, placeholder="Enter a short synopsis of the movie")
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

if 'show_feedback' not in st.session_state:
    st.session_state.show_feedback = False
if 'predicted_rating' not in st.session_state:
    st.session_state.predicted_rating = None

st.markdown("<div style='text-align:center;'>", unsafe_allow_html=True)
if st.button("Predict Rating", use_container_width=False):
    if not actors.strip():
        st.warning(" Please enter at least one actor.")
    elif not directors.strip():
        st.warning(" Please enter at least one director.")
    elif not genres.strip():
        st.warning(" Please enter at least one genre.")
    elif not synopsis.strip() or len(synopsis.strip().split()) < 5:
        st.warning(" Please provide a more detailed synopsis (at least 5 words).")
    else:
        with st.spinner("Analyzing the movie details and predicting the rating..."):
            try:
                input_actor_avg = np.mean([avg_actor_rating.get(actor.strip(), np.nan) for actor in actors.split(",")])
                input_director_avg = np.mean([avg_director_rating.get(director.strip(), np.nan) for director in directors.split(",")])

                overall_mean_rating = np.mean(list(avg_actor_rating.values()) + list(avg_director_rating.values()))
                input_actor_avg = input_actor_avg if not np.isnan(input_actor_avg) else overall_mean_rating
                input_director_avg = input_director_avg if not np.isnan(input_director_avg) else overall_mean_rating

                synopsis_embedding = sentence_model.encode([synopsis])

                input_genres = [g.strip() for g in genres.split(",")]
                genres_vector = np.zeros((1, len(genres_columns)))
                for genre in input_genres:
                    if genre in genres_columns:
                        genres_vector[0, genres_columns.index(genre)] = 1

                features = np.hstack((synopsis_embedding, genres_vector, [[input_actor_avg, input_director_avg]]))

                predicted_rating = xgb_model.predict(features)[0]
                st.session_state.predicted_rating = predicted_rating
                st.session_state.show_feedback = True
            except Exception as e:
                st.error(f"Error: {str(e)}")
st.markdown("</div>", unsafe_allow_html=True)

if st.session_state.predicted_rating is not None:
    st.markdown(
    f"""
    <div style="
        padding:15px; 
        background:#F4F9FF; 
        border:2px solid #1E88E5; 
        border-radius:12px; 
        text-align:center;
        margin:15px 0;
    ">
        <h3 style="margin:0; font-family:Segoe UI, sans-serif; color:#1E88E5;">
            Predicted Rating
        </h3>
        <p style="font-size:22px; font-weight:bold; color:#0D47A1; margin:8px 0 0 0;">
            ⭐ {st.session_state.predicted_rating:.2f} / 10
        </p>
    </div>
    """,
    unsafe_allow_html=True
    )

    chart_data = pd.DataFrame({'Metric': ['Predicted Rating'], 'Value': [st.session_state.predicted_rating]})

    bar_chart = alt.Chart(chart_data).mark_bar(size=80, cornerRadiusTopLeft=10, cornerRadiusTopRight=10).encode(
        x=alt.X('Metric:N', title='', axis=alt.Axis(labels=False, ticks=False)),
        y=alt.Y('Value:Q', title='Rating (out of 10)', scale=alt.Scale(domain=[0, 10])),
        color=alt.value('#2980B9')
    ).properties(height=300, width=300)

    pie_data = pd.DataFrame({
        'Category': ['Predicted Score', 'Remaining'],
        'Value': [st.session_state.predicted_rating, 10 - st.session_state.predicted_rating]
    })

    pie_chart = alt.Chart(pie_data).mark_arc(innerRadius=50).encode(
        theta='Value:Q',
        color=alt.Color('Category:N', scale=alt.Scale(range=['#2980B9', '#E0E0E0'])),
        tooltip=['Category', 'Value']
    ).properties(height=300, width=300)


    col1, col2 = st.columns(2)
    with col1:
        st.altair_chart(bar_chart, use_container_width=True)
    with col2:
        st.altair_chart(pie_chart, use_container_width=True)

if st.session_state.show_feedback:
    st.markdown("---")
    st.subheader("Share Your Feedback")

    emoji_slider_labels = {1: "⭐", 2: "⭐⭐", 3: "⭐⭐⭐", 4: "⭐⭐⭐⭐", 5: "⭐⭐⭐⭐⭐"}

    feedback_col1, feedback_col2 = st.columns([1, 3])

    with feedback_col1:
        if 'star_slider' not in st.session_state:
            st.session_state.star_slider = 3
        feedback_stars = st.slider("Your Rating", 1, 5, st.session_state.star_slider, key="star_slider")
        st.markdown(f"<h2 style='text-align:center;'>{emoji_slider_labels[feedback_stars]}</h2>", unsafe_allow_html=True)

    with feedback_col2:
        feedback_comment = st.text_area("Comments (optional)", placeholder="Let us know what you thought...", key="comment_box")

    if st.button("Submit Feedback"):
        try:
            with open("user_feedback.txt", "a", encoding="utf-8") as f:
                f.write(f"Predicted Rating: {st.session_state.predicted_rating:.2f}, Stars: {feedback_stars}, Comment: {feedback_comment.strip()}\n")
            st.success(" Thank you for your feedback!")
        except Exception as e:
            st.error(f" Error saving feedback: {str(e)}")

    if st.checkbox("Show Average Feedback Rating"):
        try:
            ratings = []
            with open("user_feedback.txt", "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.split(",")
                    for part in parts:
                        if "Stars" in part:
                            stars = int(part.strip().split(":")[1])
                            ratings.append(stars)
            if ratings:
                avg_rating = np.mean(ratings)
                st.progress(min(int(avg_rating * 20), 100))
                st.info(f" Average Feedback Rating from Users: **{avg_rating:.2f} / 5**")
            else:
                st.info("No feedback yet.")
        except Exception as e:
            st.error(f" Error loading feedback: {str(e)}")
