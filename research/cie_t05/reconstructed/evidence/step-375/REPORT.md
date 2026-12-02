# CIE-T05 step 375

Compact replay produced 18/156 exact original replies while held-out construction NLL regressed to 3.304 and new grounded NLL rose to 4.487. The native transfer panel again had zero correct entities, and only 3/12 paired first-letter preferences were correct. The main audit took 14.11 process CPU seconds.

A second projected Q/K edit yielded 17 exact original replies versus 16 for matched random and unmodified replay. Its grounded loss was 4.413, only 0.008 below matched random. The prefix-recovery arm reached 4.098 grounded NLL and 3.242 held-out construction NLL, both lower than the parent. It scored 16 original exact replies and no generated entities. I selected prefix-recovery training for the final 25-update sprint. This prioritizes the two held-out losses. I kept the sealed panel reserved until after freezing step 400.
