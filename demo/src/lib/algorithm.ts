export interface Post {
  id: string;
  authorId: string;
  authorHandle: string;
  content: string;
  topic: string;
  ageMinutes: number;
  isInNetwork: boolean;
  mediaType: 'none' | 'image' | 'video';
  baseEngagement: number;
}

export interface UserAction {
  postId: string;
  authorHandle: string;
  content: string;
  fav: boolean;
  reply: boolean;
  retweet: boolean;
  quote: boolean;
  dwell: number;
  videoQualityView: boolean;
}

export interface EngagementPredictions {
  fav: number;
  reply: number;
  retweet: number;
  quote: number;
  dwell: number;
  videoQualityView: number;
}

export interface ScoredPost extends Post {
  retrievalScore: number;
  engagementPredictions: EngagementPredictions;
  rankerScore: number;
  rank: number;
  source: 'in-network' | 'out-of-network';
  attentionWeights: number[];
  userTowerScore: number;
}

export interface PipelineResult {
  retrievedPosts: ScoredPost[];
  rankedPosts: ScoredPost[];
  userEmbedding: number[];
  retrievalMs: number;
  rankingMs: number;
}

// Topic dimension indices for 8-dim embedding
// [tech, sports, politics, entertainment, science, finance, culture, health]
const TOPIC_DIMS: Record<string, number> = {
  tech: 0,
  sports: 1,
  politics: 2,
  entertainment: 3,
  science: 4,
  finance: 5,
  culture: 6,
  health: 7,
};

export const MOCK_CORPUS: Post[] = [
  // Tech / AI
  {
    id: 'p1',
    authorId: 'u_elon',
    authorHandle: 'elonmusk',
    content: 'xAI Grok 3 just hit 90% on MATH benchmark. The scaling laws are not dead, they just needed more compute and better data curation.',
    topic: 'tech',
    ageMinutes: 15,
    isInNetwork: true,
    mediaType: 'none',
    baseEngagement: 0.95,
  },
  {
    id: 'p2',
    authorId: 'u_sama',
    authorHandle: 'sama',
    content: "We're releasing o3 to the public today. The jump from o1 to o3 on reasoning benchmarks is bigger than any previous model generation. AGI is closer than people think.",
    topic: 'tech',
    ageMinutes: 42,
    isInNetwork: true,
    mediaType: 'image',
    baseEngagement: 0.92,
  },
  {
    id: 'p3',
    authorId: 'u_karpathy',
    authorHandle: 'karpathy',
    content: 'Spent the weekend building a tiny transformer from scratch in pure NumPy. Reminder that attention is just a soft, differentiable dictionary lookup. The math is beautiful once it clicks.',
    topic: 'tech',
    ageMinutes: 120,
    isInNetwork: true,
    mediaType: 'none',
    baseEngagement: 0.88,
  },
  {
    id: 'p4',
    authorId: 'u_lex',
    authorHandle: 'lexfridman',
    content: 'New episode with Yann LeCun on consciousness, intelligence, and the path to AGI. 4 hours of pure ideas. Link in bio.',
    topic: 'tech',
    ageMinutes: 200,
    isInNetwork: false,
    mediaType: 'video',
    baseEngagement: 0.85,
  },
  {
    id: 'p5',
    authorId: 'u_naval',
    authorHandle: 'naval',
    content: 'AI is not replacing programmers. It is replacing the programmers who refused to use AI. The gap between those who embrace the tools and those who do not is widening every month.',
    topic: 'tech',
    ageMinutes: 310,
    isInNetwork: false,
    mediaType: 'none',
    baseEngagement: 0.82,
  },
  {
    id: 'p6',
    authorId: 'u_pmarca',
    authorHandle: 'pmarca',
    content: 'Counterintuitive: the best time to start a company is during a market downturn. Talent is available, competition pulls back, and the survivors come out forged.',
    topic: 'tech',
    ageMinutes: 450,
    isInNetwork: false,
    mediaType: 'none',
    baseEngagement: 0.78,
  },
  {
    id: 'p7',
    authorId: 'u_ylecun',
    authorHandle: 'ylecun',
    content: 'LLMs are not and will not be the path to AGI. We need architectures that can plan, reason about the physical world, and build persistent world models. Current transformers cannot do this.',
    topic: 'tech',
    ageMinutes: 55,
    isInNetwork: true,
    mediaType: 'none',
    baseEngagement: 0.87,
  },
  {
    id: 'p8',
    authorId: 'u_emostaque',
    authorHandle: 'emostaque',
    content: 'Stable Diffusion 3.5 generates photorealistic images in under 2 seconds on consumer hardware. The open source image generation ecosystem is now years ahead of closed models.',
    topic: 'tech',
    ageMinutes: 90,
    isInNetwork: true,
    mediaType: 'image',
    baseEngagement: 0.80,
  },
  {
    id: 'p9',
    authorId: 'u_jeffdean',
    authorHandle: 'jeffdean',
    content: 'TPU v5p achieves 459 teraflops per chip. When you wire 8960 of them together into a pod, you get more compute than existed in the entire world a decade ago.',
    topic: 'tech',
    ageMinutes: 180,
    isInNetwork: false,
    mediaType: 'none',
    baseEngagement: 0.75,
  },
  {
    id: 'p10',
    authorId: 'u_swyx',
    authorHandle: 'swyx',
    content: "The latency war in AI is over. Every major provider is now under 100ms TTFT. Now the competition shifts to intelligence per dollar. We're entering the commoditization phase.",
    topic: 'tech',
    ageMinutes: 25,
    isInNetwork: true,
    mediaType: 'none',
    baseEngagement: 0.72,
  },
  // Sports
  {
    id: 'p11',
    authorId: 'u_espn',
    authorHandle: 'espn',
    content: "BREAKING: LeBron James announces he's staying with the Lakers for two more years. The GOAT debate just got messier. 47,000 career points by next season?",
    topic: 'sports',
    ageMinutes: 8,
    isInNetwork: false,
    mediaType: 'image',
    baseEngagement: 0.94,
  },
  {
    id: 'p12',
    authorId: 'u_patmahomes',
    authorHandle: 'PatrickMahomes',
    content: "4th Super Bowl ring. Never gets old. This team never quit. Chiefs Kingdom forever 🏆",
    topic: 'sports',
    ageMinutes: 30,
    isInNetwork: false,
    mediaType: 'video',
    baseEngagement: 0.97,
  },
  {
    id: 'p13',
    authorId: 'u_worldathletics',
    authorHandle: 'WorldAthletics',
    content: 'NEW WORLD RECORD: Noah Lyles runs 9.81 in the 100m final. The fastest human alive just got faster. Tokyo 2024 was not the ceiling.',
    topic: 'sports',
    ageMinutes: 60,
    isInNetwork: false,
    mediaType: 'video',
    baseEngagement: 0.91,
  },
  {
    id: 'p14',
    authorId: 'u_fcbarcelona',
    authorHandle: 'FCBarcelona',
    content: "Lamine Yamal scores a free kick from 40 yards at 17 years old. Messi's heir? No — he's his own legend already.",
    topic: 'sports',
    ageMinutes: 120,
    isInNetwork: false,
    mediaType: 'video',
    baseEngagement: 0.89,
  },
  {
    id: 'p15',
    authorId: 'u_nba',
    authorHandle: 'NBA',
    content: 'Victor Wembanyama: 35 points, 17 rebounds, 8 blocks. The Spurs dynasty rebuild is happening faster than anyone predicted.',
    topic: 'sports',
    ageMinutes: 240,
    isInNetwork: false,
    mediaType: 'image',
    baseEngagement: 0.86,
  },
  {
    id: 'p16',
    authorId: 'u_bleacherreport',
    authorHandle: 'BleacherReport',
    content: "Serena Williams' daughter Olympia, age 7, is already hitting 80mph serves. Nature vs nurture debate: over.",
    topic: 'sports',
    ageMinutes: 300,
    isInNetwork: false,
    mediaType: 'video',
    baseEngagement: 0.82,
  },
  {
    id: 'p17',
    authorId: 'u_f1',
    authorHandle: 'F1',
    content: 'Max Verstappen wins Monaco for the 4th consecutive year. Red Bull dominance continues. Hamilton says this might be his last season.',
    topic: 'sports',
    ageMinutes: 180,
    isInNetwork: false,
    mediaType: 'image',
    baseEngagement: 0.84,
  },
  // Politics / News
  {
    id: 'p18',
    authorId: 'u_nytimes',
    authorHandle: 'nytimes',
    content: 'BREAKING: Senate passes landmark AI Governance Act 68-32, establishing the first federal framework for large language model regulation. Full coverage at nytimes.com',
    topic: 'politics',
    ageMinutes: 5,
    isInNetwork: false,
    mediaType: 'none',
    baseEngagement: 0.88,
  },
  {
    id: 'p19',
    authorId: 'u_potus',
    authorHandle: 'POTUS',
    content: 'Today I signed executive orders establishing the National AI Safety Institute. America will lead the world in responsible AI development. The future will be built here.',
    topic: 'politics',
    ageMinutes: 45,
    isInNetwork: false,
    mediaType: 'image',
    baseEngagement: 0.85,
  },
  {
    id: 'p20',
    authorId: 'u_bbc',
    authorHandle: 'BBCBreaking',
    content: 'European Parliament votes 412-189 to expand the EU AI Act to cover open-source models above 70B parameters. Tech companies warn of innovation chilling effects.',
    topic: 'politics',
    ageMinutes: 90,
    isInNetwork: false,
    mediaType: 'none',
    baseEngagement: 0.79,
  },
  {
    id: 'p21',
    authorId: 'u_nate',
    authorHandle: 'NateSilver538',
    content: 'New polling model update: economic confidence is the single biggest predictor of 2026 midterm outcomes, overriding incumbency, partisanship, and candidate quality by a factor of 2.',
    topic: 'politics',
    ageMinutes: 200,
    isInNetwork: false,
    mediaType: 'none',
    baseEngagement: 0.76,
  },
  {
    id: 'p22',
    authorId: 'u_reuters',
    authorHandle: 'Reuters',
    content: 'China unveils $500B state investment fund targeting semiconductor self-sufficiency by 2027. TSMC shares fall 4% on the news.',
    topic: 'politics',
    ageMinutes: 130,
    isInNetwork: false,
    mediaType: 'none',
    baseEngagement: 0.81,
  },
  // Entertainment
  {
    id: 'p23',
    authorId: 'u_variety',
    authorHandle: 'Variety',
    content: "Christopher Nolan's next film 'Odyssey' stars Tom Hanks and Zendaya. Set in the near-future deep ocean. IMAX exclusive first three weeks. Trailer drops tomorrow.",
    topic: 'entertainment',
    ageMinutes: 20,
    isInNetwork: false,
    mediaType: 'image',
    baseEngagement: 0.91,
  },
  {
    id: 'p24',
    authorId: 'u_spotify',
    authorHandle: 'Spotify',
    content: "Taylor Swift's 'Midnights (The 4am Edition)' becomes the most-streamed album in a single day with 347 million streams. The Swifties never miss.",
    topic: 'entertainment',
    ageMinutes: 80,
    isInNetwork: false,
    mediaType: 'image',
    baseEngagement: 0.93,
  },
  {
    id: 'p25',
    authorId: 'u_netflix',
    authorHandle: 'netflix',
    content: "Season 5 of Stranger Things drops all 9 episodes at midnight. No more waiting. This is how you end a generation-defining show. See you on the other side.",
    topic: 'entertainment',
    ageMinutes: 15,
    isInNetwork: false,
    mediaType: 'video',
    baseEngagement: 0.94,
  },
  {
    id: 'p26',
    authorId: 'u_a24',
    authorHandle: 'A24',
    content: "Our new film 'The Architecture of Grief' wins the Palme d'Or at Cannes. 11 minute standing ovation. We make the weird stuff so you don't have to.",
    topic: 'entertainment',
    ageMinutes: 400,
    isInNetwork: false,
    mediaType: 'image',
    baseEngagement: 0.80,
  },
  {
    id: 'p27',
    authorId: 'u_pitchfork',
    authorHandle: 'pitchfork',
    content: "Kendrick Lamar's surprise album 'The Marathon Continues' scores a rare 10.0. The GOAT of this era just reminded everyone why.",
    topic: 'entertainment',
    ageMinutes: 60,
    isInNetwork: false,
    mediaType: 'image',
    baseEngagement: 0.90,
  },
  // Science
  {
    id: 'p28',
    authorId: 'u_nasa',
    authorHandle: 'NASA',
    content: 'Webb telescope images reveal organic molecules in the atmosphere of exoplanet K2-18b — a water ocean world 120 light years away. This may be the closest we have ever come to finding signs of life.',
    topic: 'science',
    ageMinutes: 35,
    isInNetwork: false,
    mediaType: 'image',
    baseEngagement: 0.93,
  },
  {
    id: 'p29',
    authorId: 'u_nature',
    authorHandle: 'NatureNews',
    content: 'DeepMind AlphaFold 3 predicts all protein-DNA-RNA interactions with atomic precision. The last unknown molecule interaction problem in biology — solved.',
    topic: 'science',
    ageMinutes: 100,
    isInNetwork: true,
    mediaType: 'none',
    baseEngagement: 0.88,
  },
  {
    id: 'p30',
    authorId: 'u_spacex',
    authorHandle: 'SpaceX',
    content: 'Starship Flight 9 completes full orbital mission. Booster catch successful. Ship landing 200 meters from target. Mars is no longer science fiction.',
    topic: 'science',
    ageMinutes: 250,
    isInNetwork: true,
    mediaType: 'video',
    baseEngagement: 0.96,
  },
  {
    id: 'p31',
    authorId: 'u_neiltyson',
    authorHandle: 'neiltyson',
    content: 'Reminder: the Voyager 1 probe, launched in 1977, is still sending data from 24 billion kilometers away. Built with 1970s tech. Running on 22 watts. Still going.',
    topic: 'science',
    ageMinutes: 500,
    isInNetwork: false,
    mediaType: 'none',
    baseEngagement: 0.85,
  },
  {
    id: 'p32',
    authorId: 'u_cern',
    authorHandle: 'CERN',
    content: 'LHC Run 4 data confirms a new particle in the charm quark sector. Third unexpected anomaly this year. The Standard Model has more cracks than we thought.',
    topic: 'science',
    ageMinutes: 150,
    isInNetwork: false,
    mediaType: 'image',
    baseEngagement: 0.78,
  },
  // Finance
  {
    id: 'p33',
    authorId: 'u_wsj',
    authorHandle: 'WSJ',
    content: "Bitcoin surpasses $250,000 for the first time. MicroStrategy's Michael Saylor says 'we're still early.' BlackRock's ETF now holds more BTC than all other ETFs combined.",
    topic: 'finance',
    ageMinutes: 10,
    isInNetwork: false,
    mediaType: 'image',
    baseEngagement: 0.89,
  },
  {
    id: 'p34',
    authorId: 'u_unusual_whales',
    authorHandle: 'unusual_whales',
    content: 'Nvidia options volume is 12x average today. Someone is making a very large bet on Q3 earnings. $NVDA 200C expiring in 3 weeks. Interesting.',
    topic: 'finance',
    ageMinutes: 25,
    isInNetwork: false,
    mediaType: 'none',
    baseEngagement: 0.82,
  },
  {
    id: 'p35',
    authorId: 'u_chamath',
    authorHandle: 'chamath',
    content: 'The most underpriced asset in America is workforce education. Community colleges that teach AI skills have 5x better ROI than top MBA programs right now.',
    topic: 'finance',
    ageMinutes: 380,
    isInNetwork: false,
    mediaType: 'none',
    baseEngagement: 0.76,
  },
  {
    id: 'p36',
    authorId: 'u_federalreserve',
    authorHandle: 'FederalReserve',
    content: 'The FOMC has voted to hold the federal funds rate at 4.25-4.5%. Inflation continues to trend toward the 2% target. Statement and press conference at 2:30pm ET.',
    topic: 'finance',
    ageMinutes: 55,
    isInNetwork: false,
    mediaType: 'none',
    baseEngagement: 0.77,
  },
  // Health
  {
    id: 'p37',
    authorId: 'u_nejm',
    authorHandle: 'NEJM',
    content: 'Phase 3 trial: mRNA cancer vaccine personalized to tumor neoantigen profile reduces melanoma recurrence by 49% vs. pembrolizumab alone. This is the future of oncology.',
    topic: 'health',
    ageMinutes: 70,
    isInNetwork: false,
    mediaType: 'none',
    baseEngagement: 0.90,
  },
  {
    id: 'p38',
    authorId: 'u_peterattia',
    authorHandle: 'PeterAttiaMD',
    content: 'The data on zone 2 cardio continues to strengthen. 150min/week correlates with a 30% reduction in all-cause mortality independent of diet. Most people are doing too much HIIT.',
    topic: 'health',
    ageMinutes: 220,
    isInNetwork: false,
    mediaType: 'none',
    baseEngagement: 0.83,
  },
  {
    id: 'p39',
    authorId: 'u_who',
    authorHandle: 'WHO',
    content: 'Global update: malaria deaths fall 41% since 2015 due to widespread deployment of the R21/Matrix-M vaccine in sub-Saharan Africa. One of the greatest public health victories in history.',
    topic: 'health',
    ageMinutes: 480,
    isInNetwork: false,
    mediaType: 'none',
    baseEngagement: 0.87,
  },
  // Culture
  {
    id: 'p40',
    authorId: 'u_paulgraham',
    authorHandle: 'paulg',
    content: "The most important skill in the next 20 years won't be coding. It won't be prompting. It will be knowing which questions are worth asking. Taste is the new moat.",
    topic: 'culture',
    ageMinutes: 160,
    isInNetwork: true,
    mediaType: 'none',
    baseEngagement: 0.84,
  },
  {
    id: 'p41',
    authorId: 'u_vgr',
    authorHandle: 'vgr',
    content: "We're entering the age of 'abundant mediocrity.' AI makes average easy. The scarcity premium now belongs entirely to the genuinely original and deeply weird.",
    topic: 'culture',
    ageMinutes: 280,
    isInNetwork: false,
    mediaType: 'none',
    baseEngagement: 0.79,
  },
  {
    id: 'p42',
    authorId: 'u_benedictevans',
    authorHandle: 'benedictevans',
    content: 'The smartphone era was about giving everyone a computer. The AI era is about giving everyone an expert. The productivity implications have barely started to show up in the data.',
    topic: 'culture',
    ageMinutes: 340,
    isInNetwork: false,
    mediaType: 'none',
    baseEngagement: 0.77,
  },
  // More tech
  {
    id: 'p43',
    authorId: 'u_simonw',
    authorHandle: 'simonw',
    content: 'Claude can now search its own conversation history with tool use. This is the first time an LLM has native episodic memory that feels genuinely useful. Tried it for 2 hours — this changes everything.',
    topic: 'tech',
    ageMinutes: 40,
    isInNetwork: true,
    mediaType: 'none',
    baseEngagement: 0.83,
  },
  {
    id: 'p44',
    authorId: 'u_fchollet',
    authorHandle: 'fchollet',
    content: 'ARC-AGI 2 results are in. Gemini 2.0 Ultra scores 61%. o3 scores 59%. Humans still at 85%. The gap is closing faster than any prior metric. This is the benchmark that matters.',
    topic: 'tech',
    ageMinutes: 75,
    isInNetwork: true,
    mediaType: 'image',
    baseEngagement: 0.86,
  },
  {
    id: 'p45',
    authorId: 'u_darioamodei',
    authorHandle: 'DarioAmodei',
    content: "Claude 4 Opus passes a 2-week autonomous software engineering task with minimal human intervention. We're shipping this carefully, but the implications for R&D acceleration are profound.",
    topic: 'tech',
    ageMinutes: 95,
    isInNetwork: false,
    mediaType: 'none',
    baseEngagement: 0.91,
  },
  {
    id: 'p46',
    authorId: 'u_satyanadella',
    authorHandle: 'satyanadella',
    content: 'Microsoft Copilot is now deeply integrated into every Office 365 workflow. 400M enterprise users. The productivity data after 6 months is humbling — 3.1 hours saved per knowledge worker per week.',
    topic: 'tech',
    ageMinutes: 210,
    isInNetwork: false,
    mediaType: 'none',
    baseEngagement: 0.80,
  },
  // More science
  {
    id: 'p47',
    authorId: 'u_georgehotz',
    authorHandle: 'geohotstan',
    content: 'Just proved that a 70B model running quantized on a single 4090 can beat GPT-4 on coding benchmarks. Open weights always win in the end. The moat is not the model.',
    topic: 'tech',
    ageMinutes: 130,
    isInNetwork: true,
    mediaType: 'none',
    baseEngagement: 0.81,
  },
  {
    id: 'p48',
    authorId: 'u_demishassabis',
    authorHandle: 'demishassabis',
    content: 'AlphaGeometry 2 solves all 30 IMO problems from the last 3 years perfectly. Mathematical reasoning is no longer a unique human capability.',
    topic: 'science',
    ageMinutes: 50,
    isInNetwork: true,
    mediaType: 'none',
    baseEngagement: 0.89,
  },
  {
    id: 'p49',
    authorId: 'u_eliezer',
    authorHandle: 'ESYudkowsky',
    content: "We are building minds we don't understand to solve problems we can't fully specify in a world we can't predict. The pace of deployment is divorced from the pace of understanding. This should alarm you.",
    topic: 'tech',
    ageMinutes: 190,
    isInNetwork: false,
    mediaType: 'none',
    baseEngagement: 0.83,
  },
  {
    id: 'p50',
    authorId: 'u_mischapopper',
    authorHandle: 'mischapopper',
    content: 'Ran a vibe coding session for 8 hours using Claude Sonnet 4. Built a complete full-stack app with auth, payments, and a dashboard. Zero prior knowledge of the stack. This is the new normal.',
    topic: 'tech',
    ageMinutes: 65,
    isInNetwork: true,
    mediaType: 'none',
    baseEngagement: 0.74,
  },
];

export const SAMPLE_HISTORIES: Record<string, UserAction[]> = {
  tech: [
    { postId: 'p1', authorHandle: 'elonmusk', content: 'xAI Grok 3 just hit 90% on MATH benchmark.', fav: true, reply: false, retweet: true, quote: false, dwell: 22, videoQualityView: false },
    { postId: 'p2', authorHandle: 'sama', content: "We're releasing o3 to the public today.", fav: true, reply: true, retweet: false, quote: false, dwell: 28, videoQualityView: false },
    { postId: 'p3', authorHandle: 'karpathy', content: 'Spent the weekend building a tiny transformer from scratch.', fav: true, reply: false, retweet: true, quote: true, dwell: 30, videoQualityView: false },
    { postId: 'p44', authorHandle: 'fchollet', content: 'ARC-AGI 2 results are in.', fav: true, reply: false, retweet: false, quote: false, dwell: 18, videoQualityView: false },
    { postId: 'p45', authorHandle: 'DarioAmodei', content: 'Claude 4 Opus passes a 2-week autonomous software engineering task.', fav: true, reply: false, retweet: true, quote: false, dwell: 25, videoQualityView: false },
    { postId: 'p43', authorHandle: 'simonw', content: 'Claude can now search its own conversation history.', fav: false, reply: true, retweet: false, quote: false, dwell: 15, videoQualityView: false },
    { postId: 'p10', authorHandle: 'swyx', content: 'The latency war in AI is over.', fav: true, reply: false, retweet: false, quote: false, dwell: 12, videoQualityView: false },
    { postId: 'p29', authorHandle: 'NatureNews', content: 'DeepMind AlphaFold 3 predicts all protein interactions.', fav: true, reply: false, retweet: true, quote: false, dwell: 20, videoQualityView: false },
  ],
  sports: [
    { postId: 'p11', authorHandle: 'espn', content: "BREAKING: LeBron James announces he's staying with the Lakers.", fav: true, reply: true, retweet: false, quote: false, dwell: 20, videoQualityView: false },
    { postId: 'p12', authorHandle: 'PatrickMahomes', content: '4th Super Bowl ring. Never gets old.', fav: true, reply: false, retweet: true, quote: false, dwell: 28, videoQualityView: true },
    { postId: 'p13', authorHandle: 'WorldAthletics', content: 'NEW WORLD RECORD: Noah Lyles runs 9.81.', fav: true, reply: false, retweet: true, quote: true, dwell: 30, videoQualityView: true },
    { postId: 'p14', authorHandle: 'FCBarcelona', content: 'Lamine Yamal scores a free kick from 40 yards.', fav: true, reply: false, retweet: false, quote: false, dwell: 25, videoQualityView: true },
    { postId: 'p15', authorHandle: 'NBA', content: 'Victor Wembanyama: 35 points, 17 rebounds, 8 blocks.', fav: true, reply: true, retweet: false, quote: false, dwell: 18, videoQualityView: false },
    { postId: 'p17', authorHandle: 'F1', content: 'Max Verstappen wins Monaco for the 4th consecutive year.', fav: false, reply: false, retweet: false, quote: false, dwell: 10, videoQualityView: false },
    { postId: 'p16', authorHandle: 'BleacherReport', content: "Serena Williams' daughter is already hitting 80mph serves.", fav: true, reply: false, retweet: true, quote: false, dwell: 22, videoQualityView: true },
    { postId: 'p30', authorHandle: 'SpaceX', content: 'Starship Flight 9 completes full orbital mission.', fav: false, reply: false, retweet: false, quote: false, dwell: 5, videoQualityView: false },
  ],
  politics: [
    { postId: 'p18', authorHandle: 'nytimes', content: 'BREAKING: Senate passes landmark AI Governance Act.', fav: true, reply: true, retweet: false, quote: true, dwell: 26, videoQualityView: false },
    { postId: 'p19', authorHandle: 'POTUS', content: 'Today I signed executive orders establishing the National AI Safety Institute.', fav: false, reply: true, retweet: false, quote: true, dwell: 22, videoQualityView: false },
    { postId: 'p20', authorHandle: 'BBCBreaking', content: 'European Parliament votes to expand the EU AI Act.', fav: true, reply: true, retweet: true, quote: false, dwell: 24, videoQualityView: false },
    { postId: 'p21', authorHandle: 'NateSilver538', content: 'New polling model update: economic confidence is the biggest predictor.', fav: true, reply: false, retweet: true, quote: false, dwell: 20, videoQualityView: false },
    { postId: 'p22', authorHandle: 'Reuters', content: 'China unveils $500B state investment fund.', fav: true, reply: false, retweet: false, quote: false, dwell: 16, videoQualityView: false },
    { postId: 'p33', authorHandle: 'WSJ', content: 'Bitcoin surpasses $250,000 for the first time.', fav: false, reply: true, retweet: false, quote: false, dwell: 12, videoQualityView: false },
    { postId: 'p36', authorHandle: 'FederalReserve', content: 'The FOMC has voted to hold the federal funds rate.', fav: false, reply: false, retweet: true, quote: false, dwell: 14, videoQualityView: false },
    { postId: 'p42', authorHandle: 'benedictevans', content: 'The productivity implications have barely started to show up.', fav: true, reply: false, retweet: false, quote: false, dwell: 18, videoQualityView: false },
  ],
  mixed: [
    { postId: 'p3', authorHandle: 'karpathy', content: 'Spent the weekend building a tiny transformer from scratch.', fav: true, reply: false, retweet: false, quote: false, dwell: 18, videoQualityView: false },
    { postId: 'p12', authorHandle: 'PatrickMahomes', content: '4th Super Bowl ring.', fav: true, reply: false, retweet: true, quote: false, dwell: 20, videoQualityView: true },
    { postId: 'p28', authorHandle: 'NASA', content: 'Webb telescope images reveal organic molecules.', fav: true, reply: false, retweet: true, quote: false, dwell: 28, videoQualityView: false },
    { postId: 'p24', authorHandle: 'Spotify', content: "Taylor Swift's Midnights becomes the most-streamed album.", fav: false, reply: false, retweet: false, quote: false, dwell: 8, videoQualityView: false },
    { postId: 'p18', authorHandle: 'nytimes', content: 'BREAKING: Senate passes landmark AI Governance Act.', fav: false, reply: true, retweet: false, quote: false, dwell: 15, videoQualityView: false },
    { postId: 'p40', authorHandle: 'paulg', content: 'The most important skill in the next 20 years.', fav: true, reply: false, retweet: true, quote: false, dwell: 22, videoQualityView: false },
    { postId: 'p37', authorHandle: 'NEJM', content: 'Phase 3 trial: mRNA cancer vaccine.', fav: true, reply: false, retweet: false, quote: false, dwell: 16, videoQualityView: false },
    { postId: 'p30', authorHandle: 'SpaceX', content: 'Starship Flight 9 completes full orbital mission.', fav: true, reply: false, retweet: true, quote: false, dwell: 30, videoQualityView: true },
  ],
};

// ─── Embedding helpers ────────────────────────────────────────────────────────

function zeros(n: number): number[] {
  return Array(n).fill(0);
}

function dotProduct(a: number[], b: number[]): number {
  return a.reduce((sum, v, i) => sum + v * b[i], 0);
}

function l2Norm(v: number[]): number {
  return Math.sqrt(v.reduce((s, x) => s + x * x, 0)) || 1;
}

function normalize(v: number[]): number[] {
  const n = l2Norm(v);
  return v.map((x) => x / n);
}

function cosineSimilarity(a: number[], b: number[]): number {
  return dotProduct(normalize(a), normalize(b));
}

// Map a post to an 8-dim topic embedding
function postEmbedding(post: Post): number[] {
  const dim = TOPIC_DIMS[post.topic] ?? 0;
  const vec = zeros(8);
  vec[dim] = post.baseEngagement;
  // small secondary signal for related topics
  if (post.mediaType === 'video') vec[3] = (vec[3] + 0.1) % 1;
  if (post.isInNetwork) vec[6] = (vec[6] + 0.05) % 1;
  // recency bonus
  const recency = Math.max(0, 1 - post.ageMinutes / 600);
  vec[dim] = Math.min(1, vec[dim] + recency * 0.2);
  return vec;
}

// Seeded pseudo-random for deterministic noise in tests
let _seed = 42;
function seededRand(): number {
  _seed = (_seed * 1664525 + 1013904223) & 0x7fffffff;
  return _seed / 0x7fffffff;
}

function resetSeed() {
  _seed = 42;
}

// ─── Pipeline ────────────────────────────────────────────────────────────────

export function runPipeline(
  history: UserAction[],
  topKRetrieval: number = 20,
  topKDisplay: number = 10,
): PipelineResult {
  resetSeed();

  // ── 1. RETRIEVAL STAGE ─────────────────────────────────────────────────────
  const retrievalStart = Date.now();

  // Build user embedding from action history
  const userVec = zeros(8);
  history.forEach((action, idx) => {
    const post = MOCK_CORPUS.find((p) => p.id === action.postId);
    if (!post) return;
    const pVec = postEmbedding(post);
    // engagement-weighted signal
    const weight =
      (action.fav ? 1.0 : 0) +
      (action.reply ? 0.5 : 0) +
      (action.retweet ? 0.3 : 0) +
      (action.quote ? 0.4 : 0) +
      action.dwell / 30 +
      (action.videoQualityView ? 0.6 : 0);
    // recency decay: more recent actions weigh more
    const decay = Math.exp(-idx / Math.max(history.length, 1));
    pVec.forEach((v, d) => {
      userVec[d] += v * weight * decay;
    });
  });

  const userEmbedding = normalize(userVec);

  // Score all corpus posts
  const corpusWithScores = MOCK_CORPUS.map((post) => {
    const pVec = postEmbedding(post);
    const sim = cosineSimilarity(userVec, pVec);
    const noise = (seededRand() - 0.5) * 0.05;
    return { post, score: Math.max(0, sim + noise) };
  });

  corpusWithScores.sort((a, b) => b.score - a.score);
  const topKCandidates = corpusWithScores.slice(0, topKRetrieval);

  // Simulated retrieval latency 20-55ms
  const retrievalMs = Math.floor(20 + seededRand() * 35);
  // (we don't actually sleep — just annotate)

  // ── 2. RANKING STAGE ───────────────────────────────────────────────────────
  const rankingStart = Date.now();

  // Build topic affinity from history
  const topicAffinity: Record<string, number> = {};
  history.forEach((action) => {
    const post = MOCK_CORPUS.find((p) => p.id === action.postId);
    if (!post) return;
    const score = (action.fav ? 1 : 0) + (action.reply ? 0.5 : 0) + (action.retweet ? 0.3 : 0) + action.dwell / 30;
    topicAffinity[post.topic] = (topicAffinity[post.topic] ?? 0) + score;
  });
  const maxAffinity = Math.max(...Object.values(topicAffinity), 1);
  Object.keys(topicAffinity).forEach((t) => {
    topicAffinity[t] /= maxAffinity;
  });

  // Known authors from history
  const knownAuthors = new Set(history.map((a) => a.authorHandle));

  const rankedCandidates: ScoredPost[] = topKCandidates.map(({ post, score }, candidateIdx) => {
    const topicScore = topicAffinity[post.topic] ?? 0.1;
    const recency = Math.max(0, 1 - post.ageMinutes / 600);
    const mediaBonus = post.mediaType === 'video' ? 0.15 : post.mediaType === 'image' ? 0.08 : 0;
    const authorBonus = knownAuthors.has(post.authorHandle) ? 0.1 : 0;
    const networkBonus = post.isInNetwork ? 0.05 : 0;

    // Simulated transformer scores per engagement type
    const base = post.baseEngagement * topicScore;
    const fav = Math.min(1, base * (0.7 + recency * 0.3) + authorBonus + (seededRand() - 0.5) * 0.06);
    const reply = Math.min(1, base * 0.4 * (1 + authorBonus) + (seededRand() - 0.5) * 0.05);
    const retweet = Math.min(1, base * 0.35 + mediaBonus * 0.5 + (seededRand() - 0.5) * 0.05);
    const quote = Math.min(1, base * 0.2 + (seededRand() - 0.5) * 0.04);
    const dwell = Math.min(1, base * 0.5 + recency * 0.2 + mediaBonus + (seededRand() - 0.5) * 0.06);
    const videoQualityView = post.mediaType === 'video' ? Math.min(1, base * 0.6 + (seededRand() - 0.5) * 0.1) : 0;

    const engagementPredictions: EngagementPredictions = {
      fav: Math.max(0, fav),
      reply: Math.max(0, reply),
      retweet: Math.max(0, retweet),
      quote: Math.max(0, quote),
      dwell: Math.max(0, dwell),
      videoQualityView: Math.max(0, videoQualityView),
    };

    const rankerScore =
      engagementPredictions.fav * 1.0 +
      engagementPredictions.reply * 0.5 +
      engagementPredictions.retweet * 0.3 +
      engagementPredictions.dwell * 0.2 +
      networkBonus;

    // Attention weights: 8 positions from history, softmax-like
    const rawWeights = history.slice(0, 8).map((action, i) => {
      const histPost = MOCK_CORPUS.find((p) => p.id === action.postId);
      const topicMatch = histPost?.topic === post.topic ? 2.0 : 0.5;
      const authorMatch = histPost?.authorHandle === post.authorHandle ? 1.5 : 1.0;
      return topicMatch * authorMatch * Math.exp(-i * 0.3) + seededRand() * 0.2;
    });
    // Pad to 8 if history is shorter
    while (rawWeights.length < 8) rawWeights.push(seededRand() * 0.1);
    const weightSum = rawWeights.reduce((s, w) => s + w, 0) || 1;
    const attentionWeights = rawWeights.map((w) => w / weightSum);

    return {
      ...post,
      retrievalScore: score,
      engagementPredictions,
      rankerScore,
      rank: candidateIdx + 1, // temporary, will be updated
      source: post.isInNetwork ? 'in-network' : 'out-of-network',
      attentionWeights,
      userTowerScore: score,
    };
  });

  rankedCandidates.sort((a, b) => b.rankerScore - a.rankerScore);
  rankedCandidates.forEach((p, i) => {
    p.rank = i + 1;
  });

  const rankingMs = Math.floor(25 + seededRand() * 45);

  return {
    retrievedPosts: topKCandidates.map(({ post, score }, idx) => {
      const existing = rankedCandidates.find((r) => r.id === post.id);
      return {
        ...(existing ?? {
          ...post,
          engagementPredictions: { fav: 0, reply: 0, retweet: 0, quote: 0, dwell: 0, videoQualityView: 0 },
          rankerScore: 0,
          attentionWeights: Array(8).fill(0.125),
          userTowerScore: score,
        }),
        retrievalScore: score,
        rank: idx + 1,
        source: post.isInNetwork ? 'in-network' : ('out-of-network' as const),
      };
    }),
    rankedPosts: rankedCandidates.slice(0, topKDisplay),
    userEmbedding,
    retrievalMs,
    rankingMs,
  };
}
