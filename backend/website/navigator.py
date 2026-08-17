"""
Website navigation using Selenium
"""
from typing import List, Dict, Optional
import time
import config
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.chrome.options import Options

class WebsiteNavigator:
    """Navigates college website to find relevant pages"""
    
    def __init__(self):
        self.base_url = config.COLLEGE_WEBSITE_URL
        self.timeout = config.SELENIUM_TIMEOUT
        self.page_cache = {}
        self.cache_ttl = config.WEBSITE_CACHE_TTL
        self.driver = None
    
    def _init_driver(self):
        """Initialize Selenium WebDriver"""
        if self.driver is None:
            chrome_options = Options()
            chrome_options.add_argument('--headless')  # Run in background
            chrome_options.add_argument('--no-sandbox')
            chrome_options.add_argument('--disable-dev-shm-usage')
            chrome_options.add_argument('--disable-gpu')
            
            try:
                self.driver = webdriver.Chrome(options=chrome_options)
            except:
                # Fallback to Firefox
                from selenium.webdriver.firefox.options import Options as FirefoxOptions
                firefox_options = FirefoxOptions()
                firefox_options.add_argument('--headless')
                self.driver = webdriver.Firefox(options=firefox_options)
    
    def search_pages(self, query: str) -> List[Dict]:
        """Search for relevant pages on college website"""
        self._init_driver()
        
        # Check cache first
        cache_key = f"search:{query}"
        if cache_key in self.page_cache:
            timestamp, result = self.page_cache[cache_key]
            if time.time() - timestamp < self.cache_ttl:
                return result
        
        results = []
        
        try:
            # Navigate to college website
            self.driver.get(self.base_url)
            WebDriverWait(self.driver, self.timeout).until(
                EC.presence_of_element_located((By.TAG_NAME, "body"))
            )
            
            # Extract all links
            links = self.driver.find_elements(By.TAG_NAME, "a")
            
            for link in links:
                try:
                    href = link.get_attribute("href")
                    text = link.text.strip()
                    
                    if href and text and self._is_relevant(text, query):
                        results.append({
                            'title': text,
                            'url': href,
                            'relevance': self._calculate_relevance(text, query)
                        })
                except:
                    continue
            
            # Sort by relevance
            results.sort(key=lambda x: x['relevance'], reverse=True)
            
            # Limit results
            results = results[:config.MAX_WEBSITE_PAGES]
            
            # Cache results
            self.page_cache[cache_key] = (time.time(), results)
            
            return results
            
        except Exception as e:
            print(f"Error searching website: {e}")
            return []
    
    def get_page_content(self, url: str) -> Optional[str]:
        """Get content from a specific page"""
        self._init_driver()
        
        # Check cache
        cache_key = f"page:{url}"
        if cache_key in self.page_cache:
            timestamp, content = self.page_cache[cache_key]
            if time.time() - timestamp < self.cache_ttl:
                return content
        
        try:
            self.driver.get(url)
            WebDriverWait(self.driver, self.timeout).until(
                EC.presence_of_element_located((By.TAG_NAME, "body"))
            )
            
            # Extract text content
            content = self.driver.find_element(By.TAG_NAME, "body").text
            
            # Cache content
            self.page_cache[cache_key] = (time.time(), content)
            
            return content
            
        except Exception as e:
            print(f"Error getting page content: {e}")
            return None
    
    def _is_relevant(self, text: str, query: str) -> bool:
        """Check if link text is relevant to query"""
        query_words = query.lower().split()
        text_words = text.lower().split()
        
        # Check for keyword overlap
        common_words = set(query_words) & set(text_words)
        return len(common_words) > 0
    
    def _calculate_relevance(self, text: str, query: str) -> float:
        """Calculate relevance score"""
        query_words = set(query.lower().split())
        text_words = set(text.lower().split())
        
        if not query_words:
            return 0.0
        
        overlap = len(query_words & text_words)
        return overlap / len(query_words)
    
    def close(self):
        """Close Selenium driver"""
        if self.driver:
            self.driver.quit()
            self.driver = None
