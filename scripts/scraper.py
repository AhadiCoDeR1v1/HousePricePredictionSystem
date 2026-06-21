import time
import os
import pandas as pd
from bs4 import BeautifulSoup

from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from webdriver_manager.chrome import ChromeDriverManager


# -----------------------------------
# CREATE DRIVER
# -----------------------------------
def start_driver():

    options = Options()

    # options.add_argument("--headless")

    options.add_argument("--start-maximized")

    options.add_argument(
        "--disable-blink-features=AutomationControlled"
    )

    options.add_argument(
        "user-agent=Mozilla/5.0"
    )

    driver = webdriver.Chrome(
        service=Service(
            ChromeDriverManager().install()
        ),
        options=options
    )

    return driver


# -----------------------------------
# EXTRACT PROPERTY DATA
# -----------------------------------
def extract_property_data(driver, url):

    try:

        print("\nOpening:", url)

        driver.get(url)

        time.sleep(3)

        soup = BeautifulSoup(
            driver.page_source,
            "lxml"
        )

        # PRICE
        try:
            price = soup.find(
                "span",
                {"aria-label": "Price"}
            ).text.strip()
        except:
            price = None

        # AREA
        try:
            area = soup.find(
                "span",
                {"aria-label": "Area"}
            ).text.strip()
        except:
            area = None

        # BEDROOMS
        try:
            bedrooms = soup.find(
                "span",
                {"aria-label": "Beds"}
            ).text.strip()
        except:
            bedrooms = None

        # BATHROOMS
        try:
            bathrooms = soup.find(
                "span",
                {"aria-label": "Baths"}
            ).text.strip()
        except:
            bathrooms = None

        # LOCATION
        try:
            location = soup.find(
                "div",
                {"aria-label": "Location"}
            ).text.strip()
        except:
            location = None

        data = {
            "Price": price,
            "Area": area,
            "City": "Islamabad",
            "Bedrooms": bedrooms,
            "Bathrooms": bathrooms,
            "Location": location,
            "Property_Type": "House",
            "Built_in_Year": None,
            "Parking_Space": None,
            "Servant_Quarters": 0,
            "Store_Rooms": 0,
            "Kitchens": 1,
            "Drawing_Rooms": 1
        }

        print("SUCCESS")

        return data

    except Exception as e:

        print("PROPERTY ERROR:", e)

        return None


# -----------------------------------
# MAIN SCRAPER
# -----------------------------------
def scrape_zameen():

    all_data = []

    # CHANGE THIS IF NEEDED
    max_pages = 5

    for page in range(1, max_pages + 1):

        print("\n" + "=" * 50)
        print(f"SCRAPING PAGE {page}")
        print("=" * 50)

        # IMPORTANT:
        # CREATE FRESH DRIVER EACH PAGE
        driver = start_driver()

        try:

            search_url = (
                f"https://www.zameen.com/"
                f"Houses_Property/Islamabad-3-{page}.html"
            )

            driver.get(search_url)

            time.sleep(5)

            soup = BeautifulSoup(
                driver.page_source,
                "lxml"
            )

            links = []

            # -----------------------------------
            # GET ONLY REAL PROPERTY LINKS
            # -----------------------------------
            for a in soup.find_all("a", href=True):

                href = a["href"]

                # MUST START WITH /Property/
                if href.startswith("/Property/"):

                    full_link = (
                            "https://www.zameen.com" + href
                    )

                    if full_link not in links:
                        links.append(full_link)

            print("\nReal Property Links:", len(links))

            # LIMIT LINKS
            links = links[:20]

            # -----------------------------------
            # VISIT PROPERTY PAGES
            # -----------------------------------
            for link in links:

                data = extract_property_data(
                    driver,
                    link
                )

                if data:

                    all_data.append(data)

                    # SAVE CSV EVERY TIME
                    df = pd.DataFrame(all_data)

                    df.drop_duplicates(inplace=True)

                    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                    csv_path = os.path.join(base_dir, "data", "dataset.csv")
                    df.to_csv(
                        csv_path,
                        index=False,
                        encoding="utf-8"
                    )

                    print(
                        "Current Rows:",
                        len(df)
                    )

                time.sleep(3)

        except Exception as e:

            print("PAGE ERROR:", e)

        finally:

            # IMPORTANT
            driver.quit()

            print("\nDriver Closed")

            # REST
            time.sleep(5)

    print("\nSCRAPING COMPLETED")


# -----------------------------------
# RUN
# -----------------------------------
if __name__ == "__main__":

    scrape_zameen()