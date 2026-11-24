"""
Create Sample ASAP Dataset for Testing
Since the competition is closed, we'll create realistic sample data
"""

import pandas as pd
import os

print("="*70)
print("📝 CREATING SAMPLE ASAP DATASET")
print("="*70)

# Create realistic sample essays with scores
sample_essays = [
    # High quality essays (scores 10-12)
    {
        'essay_id': 1,
        'essay_set': 1,
        'essay': """More and more people use computers, but not everyone agrees that this benefits society. Those who support advances in technology believe that computers have a positive effect on people. They teach hand-eye coordination, give people the ability to learn about faraway places and people, and even allow people to talk online with other people. Others have different ideas. Some experts are concerned that people are spending too much time on their computers and less time exercising, enjoying nature, and interacting with family and friends. 

I believe that computers have a positive impact on society for several important reasons. First, computers provide access to vast amounts of information and educational resources. Students can research any topic, learn new skills through online courses, and access libraries from around the world. This democratization of knowledge helps level the playing field for students from different backgrounds.

Second, computers enhance communication and connection. Through email, social media, and video calls, people can maintain relationships across long distances. This is particularly valuable for families separated by work or education, and for building international understanding and cooperation.

Third, computers drive innovation and economic growth. Many modern jobs require computer skills, and technology creates new opportunities for entrepreneurship and creativity. From software development to digital art, computers enable people to pursue careers that didn't exist a generation ago.

While critics raise valid concerns about screen time and social isolation, these issues can be addressed through balanced use and education. The benefits of computer technology far outweigh the drawbacks when used responsibly.""",
        'domain1_score': 12
    },
    {
        'essay_id': 2,
        'essay_set': 1,
        'essay': """Technology has transformed modern life in countless ways, and computers play a central role in this transformation. While some worry about negative effects, I strongly believe that computers benefit society significantly.

One major advantage is educational access. Online learning platforms, educational videos, and digital libraries make quality education available to anyone with internet access. Students in remote areas can now learn from world-class instructors and access resources that were previously unavailable to them.

Furthermore, computers facilitate global communication and collaboration. Researchers can share findings instantly, businesses can operate across borders, and individuals can connect with diverse perspectives. This interconnectedness promotes understanding and drives progress in solving global challenges like climate change and disease.

Additionally, computers boost productivity and innovation. Automation handles repetitive tasks, allowing humans to focus on creative problem-solving. New technologies like artificial intelligence and data analysis are helping us make better decisions in healthcare, environmental protection, and urban planning.

Of course, we must address concerns about excessive screen time and digital addiction. However, these are issues of moderation, not inherent flaws in the technology. With proper education about healthy computer use, we can maximize benefits while minimizing risks. Overall, computers are powerful tools that enhance human capability and improve quality of life.""",
        'domain1_score': 11
    },
    {
        'essay_id': 3,
        'essay_set': 1,
        'essay': """The debate over computers' impact on society reveals important considerations on both sides. After careful thought, I conclude that computers provide more benefits than drawbacks to our society.

Education represents perhaps the greatest benefit. Digital resources allow personalized learning experiences that adapt to individual student needs. Students can learn at their own pace, revisit difficult concepts, and explore subjects beyond their school curriculum. This flexibility helps diverse learners succeed in ways traditional education sometimes cannot accommodate.

Professional opportunities have also expanded dramatically. Remote work, enabled by computers, allows people to balance career and family responsibilities better. Freelancing platforms connect skilled workers with clients worldwide, creating economic opportunities regardless of geographic location.

In healthcare, computers save lives through improved diagnostics, electronic health records, and telemedicine. Patients in rural areas can consult specialists remotely, and doctors can access the latest research instantly to inform treatment decisions.

Critics worry about reduced physical activity and face-to-face interaction. These concerns deserve attention, but they reflect how we choose to use technology, not inevitable consequences. By promoting digital literacy and healthy habits, we can enjoy computers' benefits while maintaining active, socially connected lives. The key is balance and intentional use.""",
        'domain1_score': 10
    },
    
    # Medium quality essays (scores 7-9)
    {
        'essay_id': 4,
        'essay_set': 1,
        'essay': """Computers have become an important part of modern life. Many people use them every day for work, school, and entertainment. I think computers are good for society because they help people in many ways.

First, computers help with education. Students can look up information for homework and learn new things online. There are many educational websites and videos that make learning easier and more interesting. This helps students get better grades and understand subjects better.

Second, computers make communication faster. People can send emails and messages instantly instead of waiting for letters. They can also video chat with family and friends who live far away. This helps people stay connected even when they are separated by distance.

Third, computers are useful for work. Many jobs require computer skills, and computers make work more efficient. People can create documents, make presentations, and organize information easily. This saves time and helps businesses run better.

Some people worry that computers cause problems like less exercise and too much screen time. While these are real concerns, people can choose to use computers in a balanced way. If people are careful about how much time they spend on computers, they can enjoy the benefits without the problems.

In conclusion, computers have a positive effect on society because they improve education, communication, and work efficiency.""",
        'domain1_score': 8
    },
    {
        'essay_id': 5,
        'essay_set': 1,
        'essay': """I believe computers are beneficial for society. They provide many advantages that make life easier and better for people.

One benefit is access to information. With computers and the internet, people can find information about anything quickly. This is helpful for students doing research and for anyone who wants to learn something new. Before computers, people had to go to libraries and search through many books.

Another benefit is that computers help people communicate. Email, social media, and video calls make it easy to stay in touch with friends and family. People can share photos and news instantly. This is especially good for people whose family members live in different places.

Computers also create job opportunities. Many companies need people who know how to use computers. Learning computer skills can help people get better jobs and earn more money. This is important in today's world where technology is everywhere.

However, there are some problems with computers. Some people spend too much time on computers and not enough time exercising or being with friends in person. Also, some information on the internet is not accurate, so people need to be careful about what they believe.

Overall, I think the good things about computers are more important than the bad things. Computers help society by providing information, improving communication, and creating opportunities.""",
        'domain1_score': 7
    },
    {
        'essay_id': 6,
        'essay_set': 1,
        'essay': """Computers are a big part of life today. Most people use them for different things. I think they are mostly good for society.

Computers help with school work. Students can type papers and do research online. This makes homework easier than writing everything by hand. Teachers also use computers to teach and keep track of grades.

People also use computers to talk to each other. Social media and email let people communicate quickly. This is convenient because you don't have to wait for mail or make phone calls. You can talk to friends anytime.

For work, computers are very useful. Many jobs need computer skills. People can work from home using computers, which saves time on commuting. Businesses use computers to keep records and communicate with customers.

Some people think computers have negative effects. They say people spend too much time on screens and don't exercise enough. There are also concerns about privacy and online safety. These are important issues to consider.

In my opinion, computers benefit society because they make many tasks easier and faster. While there are some problems, the advantages are greater. People just need to use computers responsibly and not let them take over their lives.""",
        'domain1_score': 7
    },
    
    # Lower quality essays (scores 4-6)
    {
        'essay_id': 7,
        'essay_set': 1,
        'essay': """I think computers are good because they help people do things. They are used in schools and at work. Many people have computers at home too.

Computers help students with homework. They can look things up on the internet. This makes it easier to find information. Before computers, people had to use books.

Another thing is that computers let people talk to each other. You can send messages and emails. This is faster than regular mail. People can also play games and watch videos on computers.

At work, people use computers for their jobs. They type documents and send emails to coworkers. Computers help businesses keep track of things and make work go faster.

Some people say computers are bad because kids spend too much time on them. They should go outside and play more. But computers can be educational too, so they are not all bad.

I think computers are helpful in many ways. They make life easier and help people learn new things. As long as people don't use them too much, they are good for society.""",
        'domain1_score': 5
    },
    {
        'essay_id': 8,
        'essay_set': 1,
        'essay': """Computers are everywhere now. People use them all the time. I think they are good.

They help with school. You can do research on the internet. This is better than books because its faster. Students can type their papers on computers which looks neater than handwriting.

You can also talk to friends on computers. There is email and social media. This is good because you can talk to people far away. Before computers this was harder.

Computers are also good for jobs. Lots of jobs use computers now. You need to know how to use them to get a good job. This is why schools teach computer skills.

But computers can be bad too. People spend too much time on them. They should do other things like exercise and spend time with family. Also the internet has some bad stuff on it.

So computers are mostly good but people need to be careful. They help with school and work but you shouldn't use them all the time.""",
        'domain1_score': 4
    },
    {
        'essay_id': 9,
        'essay_set': 1,
        'essay': """I think computers are good because they help people. Schools use computers and so do businesses. Many people have them at home.

With computers you can find information fast. The internet has lots of stuff on it. This helps students with homework. They can find answers to questions quickly.

People also use computers to talk to each other. You can send emails instead of letters. Social media lets you see what your friends are doing. This makes communication easier.

For work computers are important. Many jobs need you to know how to use a computer. You can type things and send emails at work. Computers make work go faster.

But some people think computers are bad. They say kids spend too much time on them and don't play outside. This might be true but computers are still useful.

In conclusion computers help society because they make things easier. They are good for school and work. People just need to not use them too much.""",
        'domain1_score': 5
    },
    {
        'essay_id': 10,
        'essay_set': 1,
        'essay': """Computers are important today. Everyone uses them. They are helpful for many things.

Students use computers for school. They can do research and type papers. This is good because it makes homework easier. Computers also have educational games.

Another use is communication. Email and social media let people talk to each other. This is faster than sending letters. You can talk to people in other countries.

At work people need computers. Most jobs use them now. You have to learn computer skills to get hired. Computers help organize information and complete tasks quickly.

Some people worry about computers. They think people use them too much. Kids might not play outside as much. There are also concerns about what people see online.

I believe computers are beneficial overall. They help with education and work. While there are some negatives, the positives are more important. Computers make life more convenient.""",
        'domain1_score': 6
    },
    
    # Additional diverse essays (scores 6-11)
    {
        'essay_id': 11,
        'essay_set': 1,
        'essay': """The impact of computers on society is a topic that generates much debate. While both sides present valid points, I believe the positive effects significantly outweigh any negatives.

From an educational standpoint, computers revolutionize learning. Digital textbooks, interactive simulations, and online courses provide engaging alternatives to traditional methods. Students with different learning styles can find resources that work best for them. For instance, visual learners benefit from video tutorials, while those who need more practice can access unlimited exercises and quizzes.

In the professional world, computers enhance productivity and create new industries. Cloud computing allows seamless collaboration across continents. Data analysis helps businesses make informed decisions. Remote work opportunities, powered by computers, offer flexibility that improves work-life balance for millions.

Healthcare advances driven by computer technology save countless lives. Medical imaging, electronic health records, and telemedicine improve diagnosis and treatment. Researchers use powerful computers to model diseases and develop new medications faster than ever before.

Critics rightfully point to concerns about screen addiction and decreased physical activity. However, these problems stem from misuse rather than inherent flaws in the technology. Education about healthy computer habits and digital literacy can address these issues effectively. Overall, computers represent one of humanity's most beneficial inventions.""",
        'domain1_score': 11
    },
    {
        'essay_id': 12,
        'essay_set': 1,
        'essay': """Computers have changed the world in many ways. I believe they are good for society because of the benefits they provide.

One important benefit is education. Students can access information instantly through online databases and educational websites. They can watch tutorials on any subject and learn at their own pace. This is especially helpful for students who need extra help or want to learn beyond what their school offers.

Computers also improve communication significantly. Families separated by work or education can stay connected through video calls and messaging. Businesses can collaborate internationally without expensive travel. Social media allows people to maintain friendships and build communities around shared interests.

In addition, computers are essential for modern work. They automate repetitive tasks, allowing humans to focus on creative and analytical work. Computer skills are now fundamental for most careers, making computer literacy an important educational goal.

While concerns about excessive screen time and social isolation have merit, these issues can be managed through education and self-discipline. Parents and schools can teach healthy technology habits. The key is finding balance rather than avoiding computers altogether.

In summary, computers benefit society by enhancing education, enabling communication, and improving workplace efficiency. Used wisely, they are valuable tools for personal and professional growth.""",
        'domain1_score': 9
    },
    {
        'essay_id': 13,
        'essay_set': 1,
        'essay': """There is a big debate about whether computers are good or bad for society. I think computers are mostly good because they help people in important ways.

First, computers make learning easier. Students can find information for projects quickly on the internet. They can also take online classes and learn new skills. Educational software and games make learning fun and interactive. This helps students understand difficult concepts better.

Second, computers help people stay connected. You can talk to family and friends through email, text messages, and video calls. This is especially nice for people whose relatives live far away. Social networks let you share pictures and updates with many people at once.

Third, computers are useful for jobs. Many careers require computer knowledge. People use computers to create presentations, analyze data, and communicate with coworkers. Knowing how to use computers well can help you get a better job.

However, there are some downsides. Some people spend too much time on computers and don't exercise enough. Others worry about privacy and security online. Children might see inappropriate content.

Despite these concerns, I think computers do more good than harm. They improve education, communication, and career opportunities. People need to learn to use them responsibly.""",
        'domain1_score': 8
    },
    {
        'essay_id': 14,
        'essay_set': 1,
        'essay': """Computers are very common now. Almost everyone uses them. I think they have both good and bad effects on society.

The good things about computers are that they help with school and work. Students can research topics and type essays. Workers can send emails and create documents. Computers make these tasks faster and easier than doing them by hand.

Computers also let people communicate. You can email people or use social media to talk to friends. This is convenient because you don't have to meet in person or make phone calls. People can share information quickly.

But there are problems with computers too. People might spend too much time on them and not enough time exercising. Kids might play video games instead of playing outside. Some information on the internet is wrong or inappropriate.

Another issue is that not everyone has access to computers. This creates inequality because people without computers can't access online resources. This is unfair to poor people who can't afford computers.

Overall, I think computers are somewhat beneficial but they also have drawbacks. Society needs to address the negative aspects while keeping the positive ones. People should use computers in moderation and make sure everyone has access to them.""",
        'domain1_score': 6
    },
    {
        'essay_id': 15,
        'essay_set': 1,
        'essay': """Computers have become a fundamental part of modern society, influencing nearly every aspect of our daily lives. After considering both perspectives, I firmly believe that computers contribute positively to society despite some legitimate concerns.

The educational benefits of computers are substantial and multifaceted. Digital resources democratize access to knowledge, allowing students from any background to access world-class educational content. Online courses, educational videos, and interactive learning platforms cater to diverse learning styles and paces. Students with disabilities can use assistive technologies to access education that might otherwise be unavailable to them. Research capabilities have expanded exponentially, enabling students to explore topics in depth and develop critical thinking skills.

From an economic perspective, computers drive innovation and growth. They enable entrepreneurship through platforms that connect creators with global audiences. Remote work capabilities, powered by computers, allow companies to access global talent pools while offering employees flexibility. New industries have emerged around computer technology, creating millions of jobs that didn't exist decades ago.

Healthcare improvements enabled by computers save lives daily. Electronic health records improve care coordination and reduce medical errors. Telemedicine expands access to healthcare in underserved areas. Advanced imaging and diagnostic tools, powered by computers, catch diseases earlier when they're more treatable. Medical research benefits from computational power that models complex biological systems and accelerates drug discovery.

Communication and social connection have been transformed by computers. While critics worry about isolation, computers actually enable connection across distances that would otherwise separate people. International collaboration on global challenges like climate change and public health relies on instant digital communication. Social movements can organize and spread awareness rapidly through digital networks.

Concerns about excessive screen time, cybersecurity, and digital divides are valid and deserve attention. However, these are challenges to address through education, policy, and technological solutions rather than reasons to reject computers entirely. Teaching digital literacy and healthy technology habits, ensuring broad access to computers and internet, and developing robust security measures can mitigate these risks while preserving benefits.

In conclusion, computers represent one of humanity's most transformative and beneficial technologies. Their positive impacts on education, economy, healthcare, and communication far outweigh the manageable challenges they present.""",
        'domain1_score': 12
    }
]

# Create DataFrame
df = pd.DataFrame(sample_essays)

# Create data directory if it doesn't exist
os.makedirs('data', exist_ok=True)

# Save to TSV file
output_path = 'data/asap_training.tsv'
df.to_csv(output_path, sep='\t', index=False)

print(f"✅ Created sample dataset: {output_path}")
print(f"📊 Dataset contains {len(df)} essays")
print(f"📝 Score range: {df['domain1_score'].min()} - {df['domain1_score'].max()}")
print(f"\n📋 Score distribution:")
print(df['domain1_score'].value_counts().sort_index())

print("\n" + "="*70)
print("✅ SAMPLE DATA READY!")
print("="*70)
print("\n💡 This is realistic sample data for testing your AES system")
print("   You can now proceed with the notebook!")
print("\n👉 Next step: Open aes_complete.ipynb in VS Code")
print("="*70)