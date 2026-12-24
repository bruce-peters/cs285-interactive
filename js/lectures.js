// Every lecture in the Fall 2023 playlist, plus Spring 2026 recordings that go with it.
const c=s=>s.trim().split(/\s+/).map(x=>x.split('/'));
export const lectures=[
[1,'Introduction and course overview','SupFHGbytvA/10:10 BYh36cb92JQ/17:55 Ufww5pzc_N0/29:02',[1]],
[2,'Supervised learning of behaviors','tbLaFtYpWWU/24:48 YivJ9KDjn-o/23:06 ppN5ORNrMos/32:23 kLuJK6wDmEM/8:32 awfrsjYnJmw/8:52',[2,3]],
[4,'Introduction to reinforcement learning','jds0Wh9jTvE/26:29 Cip5UeGrCEE/7:23 Pua9zO_YmKA/9:11 eG9-F4r5k70/5:51 dFqoGAyofUQ/9:15 hfj9mS3nTLU/3:04',[4]],
[5,'Policy gradients','GKoKNYaBvM0/14:02 VSPYKXm_hMA/13:17 VgdSubQN35g/14:52 KZd508qGFt0/15:41 QRLDAQbWc78/7:33 PEzuojy8lVo/13:32',[5]],
[6,'Actor-critic algorithms','wr00ef_TY6Q/25:13 KVHtuwVhULA/17:29 7C2DSdXX-kQ/18:32 quRjnkj-MA0/15:55 A99gFMZPw7w/3:36',[6]],
[7,'Value function methods','pP_67mTJbGw/16:17 QUbuBEY12u0/15:08 Mz7XweEMCVI/11:57 9bOurz4aCbA/17:02',[7]],
[8,'Deep RL with Q-functions','7-D8RL3D6CI/13:38 lqC9w532erw/11:57 oKfUMzfpAw0/8:35 oMUSn1eRm7A/23:41 Q-Qwjz8Zmh0/10:04 cmGSnu-PIwU/11:00',[8]],
[9,'Advanced policy gradients','ySenCHPsKJU/21:23 LtAt5M_a0dI/18:48 WuPauZgX7BM/5:50 QWnpF0FaKL4/21:08',[9,10]],
[10,'Optimal control and planning','4SL0DnxC1GM/19:20 pd9mKcH4kkk/23:12 gqTE8-tH3Iw/23:49 PHC2dm4E_VQ/13:23 4Km05TctgNw/6:21',[]],
[11,'Model-based reinforcement learning','LkTmiylbHYk/17:47 pSvjDO1B9WY/9:35 zKiyNUSLGbQ/17:09 7OjR-DSS7dM/6:54 2EWicx9uP1Q/17:22',[15]],
[12,'Model-based policy learning','UQGS4ycGv8g/15:06 2POKgmzPAto/15:04 JnHoKjSvLjs/12:53 y2WXOeZ_tvc/29:20',[16]],
[13,'Exploration, part 1','RTLeJrp5Yp4/19:52 bb3Aus4R654/15:49 VR6no95qNts/14:31 85_0i1Ug1kg/13:02 9Y9lHFgiJZ0/6:50 40-_EclzZ5Q/12:40',[19]],
[14,'Exploration, part 2','HnV3ed8wqPA/14:17 FxzreFYUkxo/15:28 N9I0jstOWCc/13:52 9O3GMntSL80/8:02',[23]],
[15,'Offline reinforcement learning, part 1','NV4oSWe1H9o/38:01 9HrN6nHoxD8/25:33 YNritd36FB0/21:20',[17]],
[16,'Offline reinforcement learning, part 2','TCn26YClkCw/31:59 tKXMLG4FKpI/7:33 KG1MsrGlPwQ/18:17 0MBLPA4gZPA/12:20',[18]],
[17,'Reinforcement learning theory basics','o1dB2xDcCuo/50:10 C0vnW9wkZRc/21:59',[20]],
[18,'Variational inference and generative models','UTMpM4orS30/20:13 VWb0ZywWpqc/19:37 4LuA5m5Hsxc/17:52 _W2eVLi8rQA/25:29',[11,12]],
[19,'Connection between inference and control','MzVlYYGtg0M/21:06 1NgU3EKHlpY/28:39 PAvT1Ypvmm4/21:26 LyG1lLf1BQc/9:54 QYY94MXgmnc/10:58',[13]],
[20,'Inverse reinforcement learning','EcxpbhDeuZw/23:50 82Sr9YqeQNc/12:29 OsO2nLfxZVQ/8:21 ubwJh6jx4Dc/14:22',[]],
[21,'RL with sequence models','egJgDbe5oaM/29:54 _CHrLrzTptg/23:40 UZS9jJUn8xo/16:59',[14]],
[22,'Meta-learning and transfer learning','y1BKW2PN4pU/44:17 ZQcznz2X0CQ/9:49 zRfEYSduARc/11:40 D6LGzeXK1_8/7:38 NgSMFMcT2Q4/13:26',[24]],
[23,'Challenges and open problems','nkl5FN3PMqs/28:25 K0sYKeM_3Is/38:01',[25]]
].map(([n,title,v,ex])=>({n,title,clips:c(v),ex}));
export const extra26={1:['DD8APgTEix4','Deep reinforcement learning'],2:['yatA09E0J00','Supervised learning of behaviors'],3:['AdiI3l2hZHI','Supervised learning of behaviors, part 2'],4:['FcpIul7rAEE','Reinforcement learning basics'],5:['S0D9REIVdg4','Policy gradients'],6:['MzIWiNzrCvw','Actor-critic'],7:['PCOyNjwyFvk','Value-based RL'],8:['lQaVa53pS-Q','Q-learning in practice'],9:['xtZe3ulf6aM','Off-policy policy gradient'],10:['m7IU5KBS4sw','Advanced policy gradient'],11:['62V4ailxwEs','Variational inference'],12:['998Zp-fHniU','Variational inference in RL'],13:['H4jYNHZy8GQ','Control as variational inference'],14:['dlpeF1--e0E','RL with sequences and LLMs'],15:['WRdDOzVNN8I','Model-based RL'],16:['fgSHHNhoLDs','Model-based RL algorithms'],17:['u2Ug046R0xk','Offline reinforcement learning'],18:['XVwSLpXEFjE','Offline RL algorithms'],19:['tHq2gcdtumQ','Exploration'],20:['Z0X7SKKE2VI','Reinforcement learning theory'],23:['O5jPvCAPytI','Exploration and skill learning'],24:['zSJ7vDBWkPk','Multi-task and hierarchical RL'],25:['TjnD0sY4e0Y','Challenges and open problems']};
// Guest talks use the same page as a lecture, with one clip and the id g1 to g6.
export const guests=[['BqZC7mDSbIg','Eric Mitchell: RL from human feedback','54:29'],['hZNqpUfqwH0','Andrea Zanette: statistical foundations of RL','1:00:15'],['CMBUdjvM3TY','Aviral Kumar, guest lecture','56:18'],['5gZnuAa55gQ','Dorsa Sadigh, guest lecture','1:01:41'],['uHiD_k96OL8','Kevin Frans, guest lecture (2026)','51:02'],['ntncGdwDUiY','Seohong Park, guest lecture (2026)','56:00']];
// Lectures with a finished page. While writing one, open the site with ?try=5 to see it before it is listed here.
const ready=[1,2,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,'g1','g2','g3','g4','g5','g6',...new URLSearchParams(globalThis.location?.search??'').getAll('try')];
export const workbooks=Object.fromEntries(ready.map(n=>[n,()=>import(`./content/${/^g/.test(n)?'guest'+n.slice(1):'lecture'+n}.js`)]));
