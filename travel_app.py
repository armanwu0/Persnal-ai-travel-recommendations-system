import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="AI Travel Genius", page_icon="✈️", layout="wide")

def load_data():
    """
    Loads an expanded dataset of travel destinations.
    This now includes a wider global variety and a specific focus on Indian tourism.
    """
    data = {
        'City': [
            'Paris', 'Tokyo', 'Bali', 'New York', 'Rome', 'Dubai', 'Bangkok', 'Reykjavik', 'Cape Town', 'Kyoto',
            'Goa', 'Jaipur', 'Delhi', 'Mumbai', 'Kerala (Kochi)', 'Varanasi', 'Rishikesh', # Indian Tourism
            'Rio de Janeiro', 'Cusco', 'Buenos Aires', 'Vancouver', 'Mexico City', 'London', 'Barcelona', 'Amsterdam', 'Berlin',
            'Marrakech', 'Cairo', 'Sydney', 'Queenstown'
        ],
        'Country': [
            'France', 'Japan', 'Indonesia', 'USA', 'Italy', 'UAE', 'Thailand', 'Iceland', 'South Africa', 'Japan',
            'India', 'India', 'India', 'India', 'India', 'India', 'India', # Indian Tourism
            'Brazil', 'Peru', 'Argentina', 'Canada', 'Mexico', 'UK', 'Spain', 'Netherlands', 'Germany',
            'Morocco', 'Egypt', 'Australia', 'New Zealand'
        ],
        'Region': [
            'Europe', 'Asia', 'Asia', 'North America', 'Europe', 'Middle East', 'Asia', 'Europe', 'Africa', 'Asia',
            'Asia', 'Asia', 'Asia', 'Asia', 'Asia', 'Asia', 'Asia', # Indian Tourism
            'South America', 'South America', 'South America', 'North America', 'North America', 'Europe', 'Europe', 'Europe', 'Europe',
            'Africa', 'Africa', 'Oceania', 'Oceania'
        ],
        'Base_Flight_Cost': [
            800, 1200, 900, 300, 850, 1000, 700, 900, 1100, 1150,
            800, 750, 700, 850, 900, 820, 810, # India
            1000, 1100, 1050, 500, 450, 750, 800, 700, 720,
            900, 950, 1300, 1400
        ],
        'Daily_Cost_USD': [
            200, 180, 80, 250, 160, 220, 60, 210, 100, 150,
            70, 60, 50, 80, 65, 40, 55, # India
            120, 90, 100, 170, 80, 190, 150, 140, 130,
            70, 60, 160, 180
        ],
        'Tags': [
            'romance art museum history food fashion shopping eiffel tower lovers',
            'technology anime sushi culture shopping neon lights temples futuristic urban',
            'beach nature spirituality yoga relaxation temples surf tropical honeymoon',
            'skyscraper broadway nightlife business park shopping melting pot city',
            'history ancient ruins colosseum art religion vatican pizza pasta culture',
            'luxury desert shopping skyscrapers gold futuristic beach heat modern',
            'street food temples nightlife market budget backpacking massage culture',
            'nature northern lights volcano ice hiking adventure cold landscape glaciers',
            'mountain beach penguins history wine safari nature wildlife table mountain',
            'culture temples history traditional tea gardens nature quiet geisha',
            'beach party nightlife relaxation portuguese seafood water sports tropical india', # Goa
            'palace fort history culture rajasthan pink city elephants shopping india', # Jaipur
            'capital history mughal india gate temples street food chaos metro india', # Delhi
            'bollywood finance colonial architecture street food nightlife gateway of india india', # Mumbai
            'backwaters nature serene spa ayurveda tea plantations beaches houseboats india', # Kerala
            'ganges spirituality ancient hinduism temples sunrise boats sacred india', # Varanasi
            'yoga spirituality ganges himalayas adventure rafting meditation ashram india', # Rishikesh
            'beach carnival christ the redeemer nightlife samba music nature sugarloaf', # Rio
            'machu picchu inca history hiking altitude mountains ancient civilization peru', # Cusco
            'tango steak european architecture art nightlife football passion argentina', # Buenos Aires
            'mountains ocean nature hiking skiing city park stanley park canada', # Vancouver
            'aztec history food museums art pyramids culture vibrant mexico', # Mexico City
            'history museums royalty theatre shopping nightlife park big ben london', # London
            'gaudi architecture beach tapas art nightlife sagrada familia park guell spain', # Barcelona
            'canals art van gogh bikes museum relaxed anne frank house europe', # Amsterdam
            'history cold war art nightlife techno music brandenburg gate berlin wall', # Berlin
            'souk market desert spices culture riad food tagine morocco', # Marrakech
            'pyramids nile history ancient civilization museum pharaohs egypt', # Cairo
            'opera house beach surf harbour bridge wildlife bondi beach koala', # Sydney
            'adventure mountains lake hiking bungee jumping skiing scenic new zealand' # Queenstown
        ]
    }
    return pd.DataFrame(data)
df = load_data()

class TravelRecommender:
    def __init__(self, dataframe):
        self.df = dataframe
        self.tfidf = TfidfVectorizer(stop_words='english')
        self.tfidf_matrix = self.tfidf.fit_transform(self.df['Tags'])

    def get_recommendations(self, user_query, budget_limit, duration, travelers):
        """
        Finds recommendations based on query, budget, duration, and traveler count.
        
        This is an improved version that calculates budget based on user inputs.
        """
        total_cost = (self.df['Base_Flight_Cost'] * travelers) + (self.df['Daily_Cost_USD'] * duration * travelers)
        budget_mask = total_cost <= budget_limit
        if not any(budget_mask):
            return None
        filtered_indices = self.df.index[budget_mask].tolist()
        user_vector = self.tfidf.transform([user_query])
        cosine_sim = cosine_similarity(user_vector, self.tfidf_matrix)
        scores = []
        for idx in filtered_indices:
            scores.append((idx, cosine_sim[0][idx]))
        scores = sorted(scores, key=lambda x: x[1], reverse=True)
        top_indices = [i[0] for i in scores[:3]]
        return self.df.iloc[top_indices]

def main():
    st.title("🌍 AI Travel Genius")
    st.markdown("Using **Machine Learning (NLP)** to match your vibe with the perfect destination from our new, expanded database!")
    with st.sidebar:
        st.header("⚙️ Your Trip Preferences")
        
        user_budget = st.slider(
            "Total Trip Budget (USD)", 
            min_value=1000, max_value=20000, value=3000, step=100
        )
        
        travelers = st.number_input("Number of Travelers", min_value=1, value=2)
        
        duration = st.slider("Duration (Days)", min_value=3, max_value=30, value=7)
        
        st.divider()
        st.info("💡 **Tip:** Describe your dream trip naturally. The more detail, the better!")
        st.markdown("Examples:\n* 'I want a relaxing beach holiday with cheap food and yoga.'\n* 'We love history, ancient ruins, and great Italian food.'\n* 'Looking for adventure in the mountains, maybe hiking or rafting.'")
    user_query = st.text_area(
        "Describe your ideal trip in one sentence:", 
        placeholder="e.g., I'm looking for a spiritual trip with yoga, meditation, and nature..."
    )
    if st.button("Find My Destination 🚀", type="primary"):
        if len(user_query) < 10:
            st.warning("Please enter a more detailed description so the AI can understand your vibe!")
        else:
            recommender = TravelRecommender(df)
            
            with st.spinner('Scanning 30+ global destinations for your perfect match...'):
                results = recommender.get_recommendations(user_query, user_budget, duration, travelers)
            if results is None or results.empty:
                st.error(
                    f"No destinations found within a budget of **${user_budget:,.0f}** "
                    f"for **{travelers} traveler(s)** for **{duration} days**. "
                    "Try increasing your budget or changing your trip description."
                )
            else:
                st.subheader(f"🎯 Top Recommendations For You")
                cols = st.columns(len(results))
                
                for idx, (i, row) in enumerate(results.iterrows()):
                    flight = row['Base_Flight_Cost'] * travelers
                    living = row['Daily_Cost_USD'] * duration * travelers
                    total = flight + living
                    
                    with cols[idx]:
                        st.success(f"**{row['City'].upper()}, {row['Country']}**")
                        st.caption(row['Region'])
                        tags_display = ", ".join(row['Tags'].split(' ')[:5])
                        st.markdown(f"**Vibe:** _{tags_display}..._")
                        
                        st.divider()
                        st.metric(label=f"Est. Total Cost ({travelers}pax, {duration} days)", value=f"${total:,.0f}")
                        data_df = pd.DataFrame({
                            "Category": ["Flights", "Hotel/Food/Other"],
                            "Cost": [flight, living]
                        })
                        st.bar_chart(data_df, x="Category", y="Cost")
                        with st.expander("See AI-Generated Itinerary Idea"):
                            st.markdown(f"**Day 1-2: Arrival & Acclimatization**")
                            st.markdown(f"Arrive in {row['City']}, check into your accommodation, and take a local exploratory walk. Find a great spot for dinner and sample the local cuisine.")
                            st.markdown(f"**Day 3-{max(3, duration-1)}: The Adventure**")
                            st.markdown(f"Dive deep into what makes {row['City']} special. This is the time to explore its famous **{row['Tags'].split()[0]}**, **{row['Tags'].split()[1]}**, and **{row['Tags'].split()[2]}**.")
                            st.markdown(f"**Day {duration}: Souvenirs & Departure**")
                            st.markdown("Enjoy a final local breakfast, do some last-minute souvenir shopping, and head to the airport for your flight home.")

if __name__ == "__main__":
    main()